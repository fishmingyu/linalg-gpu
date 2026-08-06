"""E1561: fine sweep around the promoted B8/T512 n256 reducer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research import e1558_n256_halfstore_block_sweep as coarse
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1561_n256_halfstore_block_fine_sweep.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture():
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")
    original = sub._e507_dense1024_leaf_eigh_skip_newton
    box = {}
    def wrapper(leaves):
        box["leaves"] = leaves.detach().clone(); return original(leaves)
    sub._e507_dense1024_leaf_eigh_skip_newton = wrapper
    try: sub.custom_kernel(data)
    finally: sub._e507_dense1024_leaf_eigh_skip_newton = original
    torch.cuda.synchronize()
    return box["leaves"]


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    leaves = capture(); rows = []
    for block in (5, 6, 7, 8, 9, 10, 11, 12):
        fn = lambda b=block: coarse.reduce(leaves, b, 512)
        for _ in range(5): fn()
        samples = [elapsed(fn) for _ in range(32)]
        samples.sort()
        row = {"block": block, "shared_bytes": coarse.shared_bytes(block),
               "median_ms": 0.5 * (samples[15] + samples[16]), "samples_ms": samples}
        rows.append(row); print(row["block"], row["median_ms"], flush=True)
    result = {"experiment": "E1561 n256 half-shared block fine sweep",
              "submission_sha256": EXPECTED, "rows": rows, "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__": main()
