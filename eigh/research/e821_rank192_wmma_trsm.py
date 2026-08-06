"""E821: replace scalar-FMA rank192 TRSM with WMMA panel updates.

The production CQR192 right solve uses a 16-column scalar-FMA trailing
update.  This research-only candidate specializes the existing n256 WMMA
algorithm to n192 and screens TF32x1 and TF32x3 update accuracy.  It patches
only ``_rankdef_right_solve192`` in process and never edits submission.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e821_rank192_wmma_trsm.json"
ORIGINAL_SOLVE = sub._rankdef_right_solve192
NAME_X1 = "e821_rank192_right_trsm_wmma_tf32x1_w4"
NAME_X3 = "e821_rank192_right_trsm_wmma_tf32x3_w4"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source_x1() -> str:
    source = sub._E084_TENSOR_TRSM256_SOURCE
    source = source.replace("constexpr int N = 256;", "constexpr int N = 192;")
    source = source.replace("right_trsm256_wmma_tf32x1_w4", NAME_X1)
    return source


def source_x3() -> str:
    source = source_x1().replace(NAME_X1, NAME_X3)
    old = """  float* a_hi = stage + (warp * 3 + 0) * TILE;
  float* b0_hi = stage + (warp * 3 + 1) * TILE;
  float* b1_hi = stage + (warp * 3 + 2) * TILE;
"""
    new = """  float* a_hi = stage + (warp * 6 + 0) * TILE;
  float* a_lo = stage + (warp * 6 + 1) * TILE;
  float* b0_hi = stage + (warp * 6 + 2) * TILE;
  float* b0_lo = stage + (warp * 6 + 3) * TILE;
  float* b1_hi = stage + (warp * 6 + 4) * TILE;
  float* b1_lo = stage + (warp * 6 + 5) * TILE;
"""
    if source.count(old) != 1:
        raise RuntimeError("WMMA stage anchor changed")
    source = source.replace(old, new, 1)
    old = """        a_hi[index] = wmma::__float_to_tf32(av);
        b0_hi[index] = -wmma::__float_to_tf32(b0);
        b1_hi[index] = -wmma::__float_to_tf32(b1);
"""
    new = """        const float ah = wmma::__float_to_tf32(av);
        const float b0h = wmma::__float_to_tf32(b0);
        const float b1h = wmma::__float_to_tf32(b1);
        a_hi[index] = ah;
        a_lo[index] = wmma::__float_to_tf32(av - ah);
        b0_hi[index] = -b0h;
        b0_lo[index] = -wmma::__float_to_tf32(b0 - b0h);
        b1_hi[index] = -b1h;
        b1_lo[index] = -wmma::__float_to_tf32(b1 - b1h);
"""
    if source.count(old) != 1:
        raise RuntimeError("WMMA conversion anchor changed")
    source = source.replace(old, new, 1)
    old = """        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b1h;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
"""
    new = """        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah, al;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b0l, b1h, b1l;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(al, a_lo + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b0l, b0_lo + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1l, b1_lo + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c0, al, b0h, c0);
        wmma::mma_sync(c0, ah, b0l, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
        wmma::mma_sync(c1, al, b1h, c1);
        wmma::mma_sync(c1, ah, b1l, c1);
"""
    if source.count(old) != 1:
        raise RuntimeError("WMMA mma anchor changed")
    return source.replace(old, new, 1)


@sub.memo(maxsize=1)
def kernel_x1():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source_x1(), NAME_X1), NAME_X1)


@sub.memo(maxsize=1)
def kernel_x3():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source_x3(), NAME_X3), NAME_X3)


@torch.no_grad()
def candidate_solve(matrix: torch.Tensor, lower: torch.Tensor, mode: str):
    batch, rows, n = matrix.shape
    if n != 192:
        raise ValueError(n)
    output = torch.empty_like(matrix)
    kernel = kernel_x1() if mode == "x1" else kernel_x3()
    stage_tiles = 3 if mode == "x1" else 6
    shared = (192 * 32 + 4 * stage_tiles * 256) * 4
    kernel.launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (matrix, lower, output, batch, rows, 192, 0, 0, rows, 192, 0),
        shared_mem=shared,
    )
    return output


@contextlib.contextmanager
def patched(mode: str | None):
    sub._rankdef_right_solve192 = (
        ORIGINAL_SOLVE if mode is None
        else lambda matrix, lower: candidate_solve(matrix, lower, mode)
    )
    try:
        yield
    finally:
        sub._rankdef_right_solve192 = ORIGINAL_SOLVE


def matrix_for(rotation: int | None = None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(matrix: torch.Tensor, mode: str | None):
    with patched(mode):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_inputs(matrix: torch.Tensor):
    captured = []
    original = sub._rankdef_cqr192

    def wrapper(value, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(kwargs.get("gram_precision", "highest"))
        gram = value.mT @ value
        torch.set_float32_matmul_precision(previous)
        lower = torch.empty_like(gram)
        sub._rankdef_potrf192_kernel().launch(
            (value.shape[0], 1, 1), (256, 1, 1),
            (gram, lower, value.shape[0], float(kwargs.get("ridge", 1.0e-6))),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )
        captured.append((value.detach().clone(), lower.detach().clone()))
        return ORIGINAL_SOLVE(value, lower)

    sub._rankdef_cqr192 = wrapper
    try:
        output = sub.custom_kernel(matrix)
        del output
        torch.cuda.synchronize()
    finally:
        sub._rankdef_cqr192 = original
    return captured


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1: order = tuple(reversed(order))
        row = {}
        for label, function in order: row[label] = elapsed(function)
        old_samples.append(row[False]); new_samples.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(old_samples),
        "new_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(x > 0 for x in savings),
        "old_samples_ms": old_samples, "new_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    matrix = matrix_for()
    captured = capture_inputs(matrix)
    if len(captured) != 2: raise RuntimeError(f"expected two CQR192 calls, got {len(captured)}")
    rows = {}
    for mode in ("x1", "x3"):
        numerical = []
        for value, lower in captured:
            old = ORIGINAL_SOLVE(value, lower)
            new = candidate_solve(value, lower, mode)
            numerical.append({
                "shape": list(value.shape),
                "max_abs": float((old-new).abs().amax().item()),
                "orth_l1": float((new.mT @ new - torch.eye(192,device=new.device)[None]).abs().sum(1).amax().item()),
            })
        isolated = paired(
            lambda: tuple(ORIGINAL_SOLVE(v,l) for v,l in captured),
            lambda mode=mode: tuple(candidate_solve(v,l,mode) for v,l in captured),
            16,
        )
        checker = list(check_implementation(matrix, parent(matrix, mode)))
        parent_timing = paired(
            lambda: parent(matrix, None), lambda mode=mode: parent(matrix, mode), 20
        ) if checker[0] and isolated["paired_saving_median_ms"] > 0.2 else None
        rows[mode] = {"numerical": numerical, "isolated": isolated, "checker": checker, "parent": parent_timing}
        print(mode, rows[mode], flush=True)

    eligible = [m for m in ("x1","x3") if rows[m]["checker"][0] and rows[m]["parent"] is not None and rows[m]["parent"]["paired_saving_median_ms"] >= 0.5]
    rotations = []
    selected = None
    if eligible:
        selected = max(eligible, key=lambda m: rows[m]["parent"]["paired_saving_median_ms"])
        for rotation in (17,5907,99173,20260703,271828,314159):
            local = matrix_for(rotation)
            checker = list(check_implementation(local, parent(local, selected)))
            rotations.append({"rotation": rotation, "checker": checker})
            print(rotation, checker, flush=True)
            if not checker[0]: break
    result = {
        "experiment": "E821 rank192 WMMA TRSM", "submission_sha256": EXPECTED_HASH,
        "rows": rows, "selected": selected, "rotations": rotations,
        "submission_sha256_at_finish": source_hash(), "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
