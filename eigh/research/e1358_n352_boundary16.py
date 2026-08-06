"""E1358: shrink n352 cross-split Rayleigh--Ritz from 24 to 16 columns."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1358_n352_boundary16.json"
ORIGINAL = sub._e202_small_n352_eigh
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703)


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace("def _e202_small_n352_eigh", "def e1358_small_n352_eigh", 1)
    old = "        begin ,end =rank -12 ,rank +12 \n"
    if source.count(old) != 1:
        raise RuntimeError("boundary width anchor changed")
    source = source.replace(old, "        begin ,end =rank -8 ,rank +8 \n", 1)
    if source.count("_small_n24_eigh") != 1:
        raise RuntimeError("boundary solver anchor changed")
    source = source.replace("_small_n24_eigh", "_e951_n16_eigh", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1358_small_n352_eigh"]


CANDIDATE = build_candidate()


@contextlib.contextmanager
def patched(candidate):
    sub._e202_small_n352_eigh = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e202_small_n352_eigh = ORIGINAL


def matrix(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(40, 352, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def call(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def event_ms(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs):
    call(data, False)
    call(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        row = {}
        for candidate in order:
            row[candidate] = event_ms(lambda candidate=candidate: call(data, candidate))
            samples[candidate].append(row[candidate])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": samples[False],
        "candidate_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        data = matrix(rotation)
        output = call(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        checks.append({"rotation": rotation, "checker": check})
        print(rotation, check, flush=True)
        if not check[0]:
            break
    timing = paired(matrix(), 40) if all(row["checker"][0] for row in checks) else None
    result = {
        "experiment": "E1358 n352 boundary RR16",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.03
            and timing["wins"] >= 30
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
