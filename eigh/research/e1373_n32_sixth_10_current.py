"""E1373: source-locked current 12-round versus 10-round n32 sixth sweep."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1373_n32_sixth_10_current.json"
ORIGINAL = sub._small_jacobi_eigh
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    name = "e1373_n32_warp_pair_jacobi_10"
    source = sub._N32_WARP_PAIR_SOURCE.replace("n32_warp_pair_jacobi", name)
    source = source.replace(
        "round_id < 31", "round_id < (sweep == 5 ? 10 : 31)"
    )
    image = sub._fast_nvrtc_compile(source, name)
    return sub.CUDAKernel(image, name)


@torch.no_grad()
def candidate(data):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    kernel().launch(
        (data.shape[0], 1, 1),
        (512, 1, 1),
        (data, vectors, values, data.shape[0]),
    )
    return vectors, values


@contextmanager
def patched(use_candidate):
    sub._small_jacobi_eigh = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._small_jacobi_eigh = ORIGINAL


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


def elapsed(data, use_candidate):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = parent(data, use_candidate)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=256):
    for selected in (False, True, True, False):
        output = parent(data, selected)
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {selected: elapsed(data, selected) for selected in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "base12_median_ms": statistics.median(base),
        "candidate10_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "paired_saving_mean_ms": statistics.fmean(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def specifications():
    specs = []
    for declared in (43214, 53124):
        specs.append((f"dense_seed_{declared}", 1, declared, "dense"))
        for rotation in ROTATIONS:
            rotated = _combine(declared, rotation)
            specs.append((f"dense_seed_{declared}_rot_{rotation}", 1, rotated, "dense"))
    common = (
        ("dense", 1), ("dense", 2), ("dense", 4), ("spectrum", 4),
        ("psd", 2), ("rankdef", 0), ("nearrank", 0), ("repeated", 0),
        ("clustered", 0), ("diagonal", 0), ("band", 0), ("rowscale", 0),
        ("mixed", 2),
    )
    for case_index, (case, cond) in enumerate(common):
        for seed in (116000 + case_index, 216000 + case_index):
            specs.append((f"{case}_cond{cond}_seed{seed}", cond, seed, case))
    for case_index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES)):
        seed = 316000 + case_index
        specs.append((f"{case}_seed{seed}", 0, seed, case))
    return specs


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    benchmark = generate_input(20, 32, 1, benchmark_input_seed(43214), "dense")
    current_output = parent(benchmark, False)
    candidate_output = parent(benchmark, True)
    result = {
        "experiment": "E1373 current n32 sixth sweep 12 versus 10 rounds",
        "submission_sha256": EXPECTED,
        "current_checker": list(check_implementation(benchmark, current_output)),
        "candidate_checker": list(check_implementation(benchmark, candidate_output)),
        "timing": paired(benchmark),
        "robustness": [],
    }
    del current_output, candidate_output, benchmark
    for label, cond, declared, case in specifications():
        data = generate_input(20, 32, cond, benchmark_input_seed(declared), case)
        output = parent(data, True)
        checker = list(check_implementation(data, output))
        result["robustness"].append({"label": label, "checker": checker})
        del output, data
        if not checker[0]:
            print("FAIL", label, checker, flush=True)
    result["robustness_summary"] = {
        "passed": sum(bool(row["checker"][0]) for row in result["robustness"]),
        "total": len(result["robustness"]),
    }
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "timing": result["timing"],
        "current_checker": result["current_checker"],
        "candidate_checker": result["candidate_checker"],
        "robustness_summary": result["robustness_summary"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
