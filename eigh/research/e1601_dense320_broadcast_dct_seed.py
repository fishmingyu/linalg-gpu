"""E1601: keep the n320 DCT range seed 2-D until its first batched GEMM."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7efd73881f2c2b365c0658dba9e3e9b360e70e0867223e402b1073f6c0721ad1"
OUTPUT = ROOT / "results/e1601_dense320_broadcast_dct_seed.json"
ORIGINAL = sub._e083_split320_impl
CASES = {
    "dense512": (640, 512, 2, 1029, "dense"),
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
}
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def make_candidate():
    source = inspect.getsource(ORIGINAL)
    old = "low =dct [:,:rank ].expand (batch ,-1 ,-1 ).clone ()"
    new = "low =dct [:,:rank ]"
    if source.count(old) != 1:
        raise RuntimeError(f"anchor drift: {source.count(old)}")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace["_e083_split320_impl"]


CANDIDATE = make_candidate()


@contextmanager
def patched(enabled):
    sub._e083_split320_impl = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e083_split320_impl = ORIGINAL


@torch.no_grad()
def run(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def make_data(spec, rotation=None):
    batch, n, cond, declared, case = spec
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=32):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for fn in functions.values(): fn()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
    }


def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    result = {"experiment": "E1601 n320 broadcast DCT seed", "submission_sha256": digest(), "cases": {}}
    log_gain = 0.0; safe = True
    for label, spec in CASES.items():
        data = make_data(spec); old, new = run(data, False), run(data, True)
        equality = {"vectors": bool(torch.equal(old[0], new[0])), "values": bool(torch.equal(old[1], new[1])),
                    "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
                    "values_max_abs": float((old[1] - new[1]).abs().amax())}
        checker = list(check_implementation(data, new))
        row_safe = checker[0] and equality["vectors"] and equality["values"]
        safe &= row_safe
        timing = paired(data) if row_safe else None
        if timing: log_gain += math.log(timing["medians_ms"]["production"] / timing["medians_ms"]["candidate"])
        result["cases"][label] = {"equality": equality, "checker": checker, "timing": timing}
        print(label, equality, checker, timing, flush=True)
        del data, old, new
    result["rotations"] = []
    if safe and log_gain >= 0.015:
        for label, spec in CASES.items():
            for rotation in ROTATIONS:
                data = make_data(spec, rotation); old, new = run(data, False), run(data, True)
                row = {"case": label, "rotation": rotation, "checker": list(check_implementation(data, new)),
                       "vectors_bitwise": bool(torch.equal(old[0], new[0])),
                       "values_bitwise": bool(torch.equal(old[1], new[1]))}
                result["rotations"].append(row); print("rotation", row, flush=True)
                del data, old, new
    promote = bool(len(result["rotations"]) == len(CASES) * len(ROTATIONS)
                   and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"]))
    result.update({"aggregate_log_gain": log_gain, "projected_full13_factor": math.exp(-log_gain / 13),
                   "decision": "PROMOTE" if promote else "NO_GO", "submission_sha256_at_finish": digest(),
                   "submission_modified": False})
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"log_gain": log_gain, "factor": result["projected_full13_factor"], "promote": promote}), flush=True)


if __name__ == "__main__": main()
