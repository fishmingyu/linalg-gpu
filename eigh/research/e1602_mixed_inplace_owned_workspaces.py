"""E1602: reuse caller-owned fresh band/Q workspaces in mixed exact routes."""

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
OUTPUT = ROOT / "results/e1602_mixed_inplace_owned_workspaces.json"
ORIGINALS = {
    "_e214_band32_to_tridiagonal_n512": sub._e214_band32_to_tridiagonal_n512,
    "_e1214_band32_to_tridiagonal_n512": sub._e1214_band32_to_tridiagonal_n512,
    "_e243_band32_sparse_wy_replay": sub._e243_band32_sparse_wy_replay,
    "_e549_band32_to_tridiagonal_n1024": sub._e549_band32_to_tridiagonal_n1024,
}
CASES = {
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
}
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def replace_once(function, name, old, new):
    source = inspect.getsource(function)
    if source.count(old) != 1:
        raise RuntimeError(f"{name} anchor drift: {source.count(old)}")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[name]


CANDIDATES = {
    name: replace_once(function, name, old, new)
    for (name, function), old, new in (
        (("_e214_band32_to_tridiagonal_n512", ORIGINALS["_e214_band32_to_tridiagonal_n512"]),
         "output =matrix .clone ()", "output =matrix"),
        (("_e1214_band32_to_tridiagonal_n512", ORIGINALS["_e1214_band32_to_tridiagonal_n512"]),
         "output =matrix .clone ()", "output =matrix"),
        (("_e243_band32_sparse_wy_replay", ORIGINALS["_e243_band32_sparse_wy_replay"]),
         "output =vectors .clone ()", "output =vectors"),
        (("_e549_band32_to_tridiagonal_n1024", ORIGINALS["_e549_band32_to_tridiagonal_n1024"]),
         "output =matrix .clone ()", "output =matrix"),
    )
}


@contextmanager
def patched(enabled):
    for name in ORIGINALS:
        setattr(sub, name, CANDIDATES[name] if enabled else ORIGINALS[name])
    try:
        yield
    finally:
        for name, function in ORIGINALS.items(): setattr(sub, name, function)


@torch.no_grad()
def run(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def make_data(spec, rotation=None):
    batch, n, cond, declared, case = spec
    if rotation is not None: declared = _combine(declared, rotation)
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


def elapsed(fn):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=40):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for fn in functions.values(): fn()
    torch.cuda.synchronize(); samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    saving = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {"medians_ms": {name: statistics.median(row) for name, row in samples.items()},
            "paired_saving_median_ms": statistics.median(saving),
            "wins": sum(value > 0 for value in saving), "pairs": pairs}


def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    result = {"experiment": "E1602 mixed in-place owned workspaces", "submission_sha256": digest(), "cases": {}}
    total_log = 0.0; safe = True
    for label, spec in CASES.items():
        data = make_data(spec); pristine = data.clone(); old, new = run(data, False), run(data, True)
        equality = {"vectors": bool(torch.equal(old[0], new[0])), "values": bool(torch.equal(old[1], new[1])),
                    "input_unchanged": bool(torch.equal(data, pristine)),
                    "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
                    "values_max_abs": float((old[1] - new[1]).abs().amax())}
        checker = list(check_implementation(data, new))
        row_safe = checker[0] and equality["vectors"] and equality["values"] and equality["input_unchanged"]
        safe &= row_safe; timing = paired(data) if row_safe else None
        if timing: total_log += math.log(timing["medians_ms"]["production"] / timing["medians_ms"]["candidate"])
        result["cases"][label] = {"equality": equality, "checker": checker, "timing": timing}
        print(label, equality, checker, timing, flush=True); del data, pristine, old, new
    result["rotations"] = []
    if safe and total_log >= 0.01:
        for label, spec in CASES.items():
            for rotation in ROTATIONS:
                data = make_data(spec, rotation); pristine = data.clone(); old, new = run(data, False), run(data, True)
                row = {"case": label, "rotation": rotation, "checker": list(check_implementation(data, new)),
                       "input_unchanged": bool(torch.equal(data, pristine)),
                       "vectors_bitwise": bool(torch.equal(old[0], new[0])),
                       "values_bitwise": bool(torch.equal(old[1], new[1]))}
                result["rotations"].append(row); print("rotation", row, flush=True)
                del data, pristine, old, new
    promote = bool(len(result["rotations"]) == len(CASES) * len(ROTATIONS)
                   and all(row["checker"][0] and row["input_unchanged"] and row["vectors_bitwise"] and row["values_bitwise"]
                           for row in result["rotations"]))
    result.update({"aggregate_log_gain": total_log, "projected_full13_factor": math.exp(-total_log / 13),
                   "decision": "PROMOTE" if promote else "NO_GO", "submission_sha256_at_finish": digest(),
                   "submission_modified": False})
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"log_gain": total_log, "factor": result["projected_full13_factor"], "promote": promote}), flush=True)


if __name__ == "__main__": main()
