"""E1096: source-locked paired test of a shortened sixth n32 Jacobi sweep."""

from __future__ import annotations

from contextlib import contextmanager
import functools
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
EXPECTED = "87489243ef77c763d5ec90367e05e70639ead9636f151a457515e9d9a93f53e2"
OUTPUT = ROOT / "results/e1096_n32_partial_sixth.json"
ORIGINAL = sub._small_jacobi_eigh
ROUND_COUNTS = (12, 16, 20)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernels():
    sources, names = [], []
    for rounds in ROUND_COUNTS:
        name = f"e1096_n32_partial_sixth_{rounds}"
        source = sub._N32_WARP_PAIR_SOURCE.replace("n32_warp_pair_jacobi", name)
        source = source.replace(
            "round_id < 31", f"round_id < (sweep == 5 ? {rounds} : 31)"
        )
        sources.append(source); names.append(name)
    image = sub._fast_nvrtc_compile("\n".join(sources), names[0])
    return {r: sub.CUDAKernel(image, n) for r, n in zip(ROUND_COUNTS, names)}


@torch.no_grad()
def candidate(data, rounds):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    kernels()[rounds].launch(
        (data.shape[0], 1, 1), (512, 1, 1),
        (data, vectors, values, data.shape[0]),
    )
    return vectors, values


@contextmanager
def patched(rounds):
    sub._small_jacobi_eigh = ORIGINAL if rounds is None else lambda x: candidate(x, rounds)
    try:
        yield
    finally:
        sub._small_jacobi_eigh = ORIGINAL


def matrix(rotation=None):
    declared = 43214 if rotation is None else _combine(43214, rotation)
    return generate_input(20, 32, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(data, rounds):
    with patched(rounds):
        return sub.custom_kernel(data)


def elapsed(data, rounds):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = parent(data, rounds); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, rounds, pairs=64):
    for selected in (None, rounds, rounds, None):
        output = parent(data, selected); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (None, rounds) if not index & 1 else (rounds, None)
        row = {selected: elapsed(data, selected) for selected in order}
        base.append(row[None]); trial.append(row[rounds]); savings.append(row[None] - row[rounds])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix(); variants = {}
    for rounds in ROUND_COUNTS:
        output = parent(data, rounds)
        checker = list(check_implementation(data, output)); del output
        timing = paired(data, rounds) if checker[0] else None
        variants[str(rounds)] = {"checker": checker, "timing": timing}
        print(rounds, variants[str(rounds)], flush=True)
    result = {
        "experiment": "E1096 n32 shortened sixth sweep",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
