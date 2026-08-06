"""E1593: remove rankdef512's projector[:, :, :128] materialization.

The Gram GEMM accepts the original leading dimension 512.  A specialized
TRSM128 reader uses source batch/row strides from the parent n512 storage and
still writes the same contiguous n128 output.  POTRF and panel arithmetic are
unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import inspect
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
EXPECTED = "93dd9e67a10415a3d04a0d269ac414e6e92fb432aabb33b8f5a895571f88cf1c"
OUTPUT = ROOT / "results/e1593_rankdef_strided_cqr128.json"
NAME = "e1593_right_trsm128_parent_ld512"
ORIGINAL_PARENT = sub._rankdef_eigh_512_guarded
ORIGINAL_CQR = sub._rankdef_cqr128
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def trsm_source():
    text = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 128;")
        .replace("constexpr int PANEL = 16;", "constexpr int PANEL = 32;")
        .replace("right_trsm160_block16_rows32", NAME)
    )
    old = "const float* source = matrix + (long long)matrix_id * rows * N;"
    new = "const float* source = matrix + (long long)matrix_id * 512 * 512;"
    if text.count(old) != 1:
        raise RuntimeError(f"source base anchor drift: {text.count(old)}")
    text = text.replace(old, new, 1)
    old = "row < rows ? source[(long long)row * N + column] : 0.0f;"
    new = "row < rows ? source[(long long)row * 512 + column] : 0.0f;"
    if text.count(old) != 1:
        raise RuntimeError(f"source row anchor drift: {text.count(old)}")
    return text.replace(old, new, 1)


@functools.cache
def trsm_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(trsm_source(), NAME), NAME)


@torch.no_grad()
def strided_solve(matrix, lower):
    if matrix.shape[1:] != (512, 128) or matrix.stride(1) != 512:
        raise ValueError((matrix.shape, matrix.stride()))
    output = torch.empty(matrix.shape, device=matrix.device, dtype=matrix.dtype)
    trsm_kernel().launch(
        (matrix.shape[0], 16, 1),
        (128, 1, 1),
        (matrix, lower, output, matrix.shape[0], 512),
        shared_mem=128 * 33 * 4,
    )
    return output


@torch.no_grad()
def candidate_cqr(matrix, *, ridge, gram_precision):
    if matrix.shape[1:] != (512, 128) or matrix.stride(1) != 512:
        return ORIGINAL_CQR(matrix, ridge=ridge, gram_precision=gram_precision)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (128, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._E095_N128_TRI + 1) * 4,
    )
    return strided_solve(matrix, lower)


def build_parent():
    source = inspect.getsource(ORIGINAL_PARENT)
    old = "projector [:,:,:128 ].clone ()"
    if source.count(old) != 1:
        raise RuntimeError(f"parent clone anchor drift: {source.count(old)}")
    namespace = dict(sub.__dict__)
    namespace["_rankdef_cqr128"] = candidate_cqr
    exec(source.replace(old, "projector [:,:,:128 ]", 1), namespace)
    return namespace["_rankdef_eigh_512_guarded"]


CANDIDATE_PARENT = build_parent()


@contextmanager
def patched(enabled):
    sub._rankdef_eigh_512_guarded = CANDIDATE_PARENT if enabled else ORIGINAL_PARENT
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL_PARENT


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def run(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=40):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix_for()
    old = run(data, False)
    new = run(data, True)
    torch.cuda.synchronize()
    equality = {
        "vectors": bool(torch.equal(old[0], new[0])),
        "values": bool(torch.equal(old[1], new[1])),
        "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
        "values_max_abs": float((old[1] - new[1]).abs().amax()),
    }
    checker = list(check_implementation(data, new))
    timing = paired(data) if checker[0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.08 and timing["wins"] >= 28:
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            base = run(local, False)
            trial = run(local, True)
            local_checker = list(check_implementation(local, trial))
            row = {
                "rotation": rotation,
                "checker": local_checker,
                "vectors_bitwise": bool(torch.equal(base[0], trial[0])),
                "values_bitwise": bool(torch.equal(base[1], trial[1])),
            }
            rotations.append(row)
            print("rotation", row, flush=True)
            if not local_checker[0]:
                break
    promote = bool(
        equality["vectors"] and equality["values"]
        and checker[0]
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in rotations)
    )
    result = {
        "experiment": "E1593 rankdef strided first CQR128",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "checker": checker,
        "timing": timing,
        "kill_criteria": {"parent_saving_ms": 0.08, "wins_of_40": 28},
        "rotations": rotations,
        "promote": promote,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
