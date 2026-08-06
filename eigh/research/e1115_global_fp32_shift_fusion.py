"""E1115: screen one-pass FP32 shift/scale across live dense n512 routes."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1b7147498ead4bddf38700dd3c973d5327a36acd2e1cbd963d0eea5ed4718f31"
OUTPUT = ROOT / "results/e1115_global_fp32_shift_fusion.json"
ORIGINAL = sub._shift_scale_symmetric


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


@contextmanager
def patched(enabled):
    sub._shift_scale_symmetric = fused if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._shift_scale_symmetric = ORIGINAL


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
def screen(data):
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
    for index in range(16):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            label = "candidate" if enabled else "base"
            row[label] = elapsed(lambda flag=enabled: parent(data, flag))
            samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    return {
        "checker": checker,
        "equality": equality,
        "timing": {
            "base_median_ms": statistics.median(samples["base"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "samples": samples,
        },
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = {
        "dense512": generate_input(
            640, 512, 2, benchmark_input_seed(1029), "dense"
        ),
        "mixed512": generate_input(
            640, 512, 2, benchmark_input_seed(770001), "mixed"
        ),
    }
    result = {
        "experiment": "E1115 global FP32 shift-scale fusion",
        "submission_sha256": EXPECTED,
        "cases": {name: screen(data) for name, data in cases.items()},
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
