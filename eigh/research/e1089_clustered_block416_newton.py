"""E1089: correct the low-precision p80 replay inside its 416 block."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8ea84fc359fde12b0402ad75d11f39bb50bc1eec4d0f9936e8bbf2870f3d79fe"
OUTPUT = ROOT / "results/e1089_clustered_block416_newton.json"
ORIGINAL_ACTIVE = sub._clustered_qr_active176_compact
ORIGINAL_ROUTE = sub._clustered512_eigh_qr


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_active():
    source = inspect.getsource(ORIGINAL_ACTIVE).replace(
        "def _clustered_qr_active176_compact (", "def e1089_active (", 1
    )
    old = '''            transformed =triangular .mT @panel .mT 
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
'''
    new = '''            torch .set_float32_matmul_precision ("high")
            transformed =triangular .mT @panel .mT 
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
            gram416 =active .mT @active 
            gram416 .mul_ (-0.5 )
            gram416 .diagonal (dim1 =-2 ,dim2 =-1 ).add_ (1.5 )
            corrected416 =active @gram416 
            active .copy_ (corrected416 )
            torch .set_float32_matmul_precision ("highest")
'''
    if source.count(old) != 1:
        raise RuntimeError("p80 replay anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1089_active"]


CANDIDATE_ACTIVE = build_active()


@torch.no_grad()
def candidate_route(data, *, fast_active=False):
    saved = sub._clustered_qr_active176_compact
    sub._clustered_qr_active176_compact = CANDIDATE_ACTIVE
    try:
        # The local 416 correction replaces the route-level full Newton.
        return ORIGINAL_ROUTE(data, fast_active=False)
    finally:
        sub._clustered_qr_active176_compact = saved


@contextmanager
def patched(enabled):
    sub._clustered512_eigh_qr = candidate_route if enabled else ORIGINAL_ROUTE
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL_ROUTE


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=24):
    for enabled in (False, True, True, False):
        output = parent(data, enabled); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        base.append(row[False]); trial.append(row[True]); savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    output = parent(data, True)
    checker = list(check_implementation(data, output)); del output
    timing = paired(data) if checker[0] else None
    result = {
        "experiment": "E1089 clustered p80 high plus block416 Newton",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
