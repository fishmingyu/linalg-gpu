"""E1125: screen a compact TF32x1 POTRF256 trailing update."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"
OUTPUT = ROOT / "results/e1125_potrf256_tf32x1_screen.json"
NAME = "e1125_potrf256_strided_tf32x1_w19"
ORIGINAL = sub._e084_potrf256_strided
SHARED = (256 * 257 // 2 + 8 + 19 * 3 * 256) * 4


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    code = sub._E084_POTRF256_SOURCE.replace(
        "potrf256_strided_tf32x3_w19", NAME, 1
    )
    old_pointers = """  float* a_hi = stage + (warp * 5 + 0) * TILE_FLOATS;
  float* a_lo = stage + (warp * 5 + 1) * TILE_FLOATS;
  float* b_hi = stage + (warp * 5 + 2) * TILE_FLOATS;
  float* b_lo = stage + (warp * 5 + 3) * TILE_FLOATS;
  float* c_tile = stage + (warp * 5 + 4) * TILE_FLOATS;"""
    new_pointers = """  float* a_hi = stage + (warp * 3 + 0) * TILE_FLOATS;
  float* b_hi = stage + (warp * 3 + 1) * TILE_FLOATS;
  float* c_tile = stage + (warp * 3 + 2) * TILE_FLOATS;"""
    if code.count(old_pointers) != 1:
        raise RuntimeError("POTRF stage pointer anchor changed")
    code = code.replace(old_pointers, new_pointers, 1)
    for line in (
        "        a_lo[index] = wmma::__float_to_tf32(av - ah);\n",
        "        b_lo[index] = -wmma::__float_to_tf32(bv - bh);\n",
        "        wmma::load_matrix_sync(al, a_lo + k0, 16);\n",
        "        wmma::load_matrix_sync(bl, b_lo + k0 * 16, 16);\n",
        "        wmma::mma_sync(c, al, bh, c);\n",
        "        wmma::mma_sync(c, ah, bl, c);\n",
    ):
        if code.count(line) != 1:
            raise RuntimeError(f"POTRF x1 anchor changed: {line.strip()}")
        code = code.replace(line, "", 1)
    code = code.replace(
        "wmma::precision::tf32, wmma::row_major> ah, al;",
        "wmma::precision::tf32, wmma::row_major> ah;",
        1,
    ).replace(
        "wmma::precision::tf32, wmma::row_major> bh, bl;",
        "wmma::precision::tf32, wmma::row_major> bh;",
        1,
    )
    return code


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def potrf(matrix, diagonal_scale, *, leading_dimension, row_offset,
          column_offset, ridge):
    output = torch.empty(
        (matrix.shape[0], 256, 256), device=matrix.device, dtype=matrix.dtype
    )
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (608, 1, 1),
        (
            matrix, diagonal_scale, output, matrix.shape[0],
            leading_dimension, row_offset, column_offset, float(ridge),
        ),
        shared_mem=SHARED,
    )
    return output


@contextmanager
def patched(enabled):
    sub._e084_potrf256_strided = potrf if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e084_potrf256_strided = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    for fn in (old, new, new, old):
        output = fn(); del output
    samples = {"base": [], "candidate": []}; savings = []
    for index in range(pairs):
        order = (("base", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn); samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    return {
        "base_median_ms": statistics.median(samples["base"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    dense1024 = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    dense2048 = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )

    rhs = dense1024[:, :, :256].contiguous()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = rhs.mT @ rhs
    torch.set_float32_matmul_precision(previous)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    base_factor = ORIGINAL(
        gram, scale, leading_dimension=256, row_offset=0,
        column_offset=0, ridge=1.0e-6,
    )
    x1_factor = potrf(
        gram, scale, leading_dimension=256, row_offset=0,
        column_offset=0, ridge=1.0e-6,
    )
    shifted = gram.clone()
    shifted.diagonal(dim1=-2, dim2=-1).add_(scale[:, None] * 1.0e-6)
    factor_screen = {
        "max_abs_diff": float((base_factor - x1_factor).abs().amax()),
        "relative_factor_residual_max": float(
            ((x1_factor @ x1_factor.mT - shifted).norm(dim=(-2, -1))
             / shifted.norm(dim=(-2, -1)).clamp_min(1.0e-30)).amax()
        ),
        "timing": paired(
            lambda: ORIGINAL(
                gram, scale, leading_dimension=256, row_offset=0,
                column_offset=0, ridge=1.0e-6,
            ),
            lambda: potrf(
                gram, scale, leading_dimension=256, row_offset=0,
                column_offset=0, ridge=1.0e-6,
            ),
            24,
        ),
    }

    cases = {}
    for name, data in (("dense1024", dense1024), ("dense2048", dense2048)):
        output = parent(data, True)
        checker = list(check_implementation(data, output)); del output
        timing = None
        if checker[0]:
            timing = paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                12,
            )
        cases[name] = {"checker": checker, "timing": timing}
        print(name, cases[name], flush=True)
    result = {
        "experiment": "E1125 POTRF256 TF32x1 screen",
        "submission_sha256": EXPECTED,
        "factor": factor_screen,
        "cases": cases,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
