"""E1595: reuse the implicit-identity n128 inverse in rankdef complement."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
EXPECTED = "6214d0043197c847f447c387585e7148d882f81d7bc5ae7769988c1fc2c9f88c"
OUTPUT = ROOT / "results/e1595_rankdef_inverse128_reuse.json"
ORIGINAL = sub._rankdef_householder_complement
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    old = "inverse_transpose =_rankdef_right_solve128 (eye_rank .clone (),lower )"
    new = "inverse_transpose =_e959_lapack_inverse_lt128 (lower )"
    if source.count(old) != 1:
        raise RuntimeError(f"anchor drift: {source.count(old)}")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace["_rankdef_householder_complement"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._rankdef_householder_complement = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._rankdef_householder_complement = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def run(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(data, pairs=40):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for function in functions.values(): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order: samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    data = matrix_for()
    old, new = run(data, False), run(data, True)
    equality = {
        "vectors": bool(torch.equal(old[0], new[0])),
        "values": bool(torch.equal(old[1], new[1])),
        "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
        "values_max_abs": float((old[1] - new[1]).abs().amax()),
    }
    checker = list(check_implementation(data, new))
    timing = paired(data) if checker[0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.04 and timing["wins"] >= 28:
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            base, trial = run(local, False), run(local, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(local, trial)),
                "vectors_bitwise": bool(torch.equal(base[0], trial[0])),
                "values_bitwise": bool(torch.equal(base[1], trial[1])),
            }
            rotations.append(row); print("rotation", row, flush=True)
            if not row["checker"][0]: break
    promote = bool(
        equality["vectors"] and equality["values"] and checker[0]
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in rotations)
    )
    result = {
        "experiment": "E1595 rankdef reuse implicit identity inverse128",
        "submission_sha256": digest(), "default_queue_only": True,
        "equality": equality, "checker": checker, "timing": timing,
        "kill_criteria": {"parent_saving_ms": 0.04, "wins_of_40": 28},
        "rotations": rotations, "promote": promote,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_sha256_at_finish": digest(), "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
