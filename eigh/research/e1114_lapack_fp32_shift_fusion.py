"""E1114: use the existing one-pass shift/scale kernel for LAPACK FP32 children."""

from contextlib import contextmanager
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
EXPECTED = "c9dce104854d6599b61110f08d1757b8cf0bd3d241976541e4ab2c51934a1258"
OUTPUT = ROOT / "results/e1114_lapack_fp32_shift_fusion.json"
ORIGINAL = sub._lapack_child_shift_scale


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def fused(matrix, center, radius):
    output = torch.empty_like(matrix)
    total = matrix.numel()
    sub._shift_scale_symmetric_kernel[(triton.cdiv(total, 4096),)](
        matrix,
        center,
        radius,
        output,
        total,
        n=matrix.shape[-1],
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


# Keep Triton's namespace explicit without changing submission globals.
import triton


@contextmanager
def patched(enabled):
    sub._lapack_child_shift_scale = fused if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._lapack_child_shift_scale = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    base = parent(data, False)
    trial = parent(data, True)
    checker = list(check_implementation(data, trial))
    equality = {
        "q_equal": bool(torch.equal(base[0], trial[0])),
        "l_equal": bool(torch.equal(base[1], trial[1])),
        "q_max_abs": float((base[0] - trial[0]).abs().amax()),
        "l_max_abs": float((base[1] - trial[1]).abs().amax()),
    }
    for _ in range(3):
        parent(data, False)
        parent(data, True)
    samples = {"base": [], "candidate": []}
    savings = []
    for index in range(24):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            label = "candidate" if enabled else "base"
            row[label] = elapsed(lambda flag=enabled: parent(data, flag))
            samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    result = {
        "experiment": "E1114 LAPACK FP32 shift-scale fusion",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "equality": equality,
        "timing": {
            "base_median_ms": statistics.median(samples["base"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "samples": samples,
        },
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
