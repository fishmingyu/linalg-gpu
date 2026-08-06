"""E1147: fuse spectral-complement projection subtraction into GEMM."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "16aaca2ba0fdb1a2b4dd72dfd07ff03c7153edb877b523047c942f9bf58a81e2"
OUTPUT = ROOT / "results/e1147_spectral_complement_baddbmm.json"
ORIGINAL_ASYMMETRIC = sub._asymmetric_split_finish
ORIGINAL_SPECTRAL = sub.spectral_split_fast_cholesky


namespace = dict(sub.__dict__)
source = inspect.getsource(ORIGINAL_ASYMMETRIC).replace(
    "def _asymmetric_split_finish ", "def e1147_asymmetric_split_finish ", 1
)
old = """            high -=low @(low .mT @high )"""
new = """            projection =low .mT @high
            torch .baddbmm (high ,low ,projection ,beta =1.0 ,alpha =-1.0 ,out =high ,)"""
if source.count(old) != 1:
    raise RuntimeError("asymmetric complement anchor changed")
source = source.replace(old, new, 1)
exec(source, namespace)
CANDIDATE_ASYMMETRIC = namespace["e1147_asymmetric_split_finish"]

namespace["_asymmetric_split_finish"] = CANDIDATE_ASYMMETRIC
source = inspect.getsource(ORIGINAL_SPECTRAL).replace(
    "def spectral_split_fast_cholesky ",
    "def e1147_spectral_split_fast_cholesky ",
    1,
)
old = """    high -=low @(low .mT @high )"""
new = """    projection =low .mT @high
    torch .baddbmm (high ,low ,projection ,beta =1.0 ,alpha =-1.0 ,out =high ,)"""
if source.count(old) != 1:
    raise RuntimeError("generic spectral complement anchor changed")
source = source.replace(old, new, 1)
exec(source, namespace)
CANDIDATE_SPECTRAL = namespace["e1147_spectral_split_fast_cholesky"]


@contextmanager
def patched(enabled):
    sub._asymmetric_split_finish = (
        CANDIDATE_ASYMMETRIC if enabled else ORIGINAL_ASYMMETRIC
    )
    sub.spectral_split_fast_cholesky = (
        CANDIDATE_SPECTRAL if enabled else ORIGINAL_SPECTRAL
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_ASYMMETRIC
        sub.spectral_split_fast_cholesky = ORIGINAL_SPECTRAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, repeats=12):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(
                lambda enabled=enabled: parent(data, enabled)
            )
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    specs = {
        "dense512": (640, 512, 2, 1029, "dense"),
        "dense2048": (8, 2048, 1, 224466, "dense"),
        "mixed512": (640, 512, 2, 770001, "mixed"),
        "rankdef512": (640, 512, 0, 770003, "rankdef"),
        "lapack_even512": (
            640, 512, 0, 780001, "lapack_dense_even_spectrum"
        ),
    }
    result = {
        "experiment": "E1147 spectral complement baddbmm",
        "submission_sha256": digest,
        "cases": {},
    }
    for name, (batch, n, cond, seed, case) in specs.items():
        data = generate_input(
            batch, n, cond, benchmark_input_seed(seed), case
        )
        base = parent(data, False)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        row = {
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, candidate)),
            "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
            "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
        }
        del base, candidate
        if row["candidate_checker"][0]:
            row["timing"] = paired(data)
        result["cases"][name] = row
        print(name, row, flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
