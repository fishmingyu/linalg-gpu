"""E1120: paired parent test for direct recursive block backtransforms."""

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
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"
OUTPUT = ROOT / "results/e1120_mixed512_direct_block_ab.json"
ORIGINAL = sub._recursive_block_backtransform


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def direct(basis, child_vectors):
    batch, n, _ = basis.shape
    rank = n // 2
    vectors = torch.empty_like(basis)
    torch.bmm(
        basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank]
    )
    torch.bmm(
        basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:]
    )
    return vectors


@contextmanager
def patched(enabled):
    sub._recursive_block_backtransform = direct if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._recursive_block_backtransform = ORIGINAL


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
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    base = parent(data, False)
    trial = parent(data, True)
    checker = list(check_implementation(data, trial))
    equality = {
        "q_equal": bool(torch.equal(base[0], trial[0])),
        "l_equal": bool(torch.equal(base[1], trial[1])),
        "q_max_abs": float((base[0] - trial[0]).abs().amax()),
        "l_max_abs": float((base[1] - trial[1]).abs().amax()),
    }
    for _ in range(4):
        parent(data, False)
        parent(data, True)
    samples = {"base": [], "candidate": []}
    savings = []
    for index in range(32):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            label = "candidate" if enabled else "base"
            row[label] = elapsed(lambda flag=enabled: parent(data, flag))
            samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    result = {
        "experiment": "E1120 mixed512 direct block backtransform A/B",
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
