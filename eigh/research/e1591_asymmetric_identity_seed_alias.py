"""E1591: avoid materializing spectral split identity seeds.

The asymmetric path immediately computes low_projector @ seed, so the seed is
never mutated.  Pass the expanded identity view directly and let GEMM consume
the zero-batch-stride operand.  This removes one n x n/2 copy per split level.
"""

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
EXPECTED = "12700e063ede27f362c878facec04eb14847667c260ac58609643ab6eb29121c"
OUTPUT = ROOT / "results/e1591_asymmetric_identity_seed_alias.json"
ORIGINAL = sub.spectral_split_fast_cholesky
CASES = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
}
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    anchor = "eye [:,:,:rank ].clone (),range_iterations"
    if source.count(anchor) != 1:
        raise RuntimeError(f"anchor drift: {source.count(anchor)}")
    source = source.replace(anchor, "eye [:,:,:rank ],range_iterations", 1)
    for old, new in (
        ("low =eye [:,:,:rank ].clone ()", "low =eye [:,:,:rank ]"),
        ("high =eye [:,:,rank :].clone ()", "high =eye [:,:,rank :]"),
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"standard seed anchor drift: {old} count={source.count(old)}")
        source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["spectral_split_fast_cholesky"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub.spectral_split_fast_cholesky = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL


def make_data(spec, rotation=None):
    batch, n, cond, declared, case = spec
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def run(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=24):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1591 asymmetric identity seed alias",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "cases": {},
    }
    log_gain = 0.0
    for label, spec in CASES.items():
        data = make_data(spec)
        old = run(data, False)
        new = run(data, True)
        torch.cuda.synchronize()
        equality = {
            "vectors": bool(torch.equal(old[0], new[0])),
            "values": bool(torch.equal(old[1], new[1])),
            "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
            "values_max_abs": float((old[1] - new[1]).abs().amax()),
        }
        checker = list(check_implementation(data, new))
        timing = paired(data) if checker[0] else None
        if timing is not None:
            log_gain += math.log(
                timing["medians_ms"]["production"] / timing["medians_ms"]["candidate"]
            )
        result["cases"][label] = {"equality": equality, "checker": checker, "timing": timing}
        print(label, equality, checker, timing, flush=True)
        del data, old, new
        torch.cuda.empty_cache()
    result["log_speedup_sum"] = log_gain
    result["projected_full13_geomean_factor"] = math.exp(-log_gain / 13.0)
    result["decision"] = (
        "CONTINUE_ROTATIONS"
        if all(row["checker"][0] for row in result["cases"].values())
        and log_gain >= 0.015
        else "NO_GO"
    )
    result["rotations"] = []
    if result["decision"] == "CONTINUE_ROTATIONS":
        for label, spec in CASES.items():
            for rotation in ROTATIONS:
                data = make_data(spec, rotation)
                old = run(data, False)
                new = run(data, True)
                checker = list(check_implementation(data, new))
                row = {
                    "case": label,
                    "rotation": rotation,
                    "checker": checker,
                    "vectors_bitwise": bool(torch.equal(old[0], new[0])),
                    "values_bitwise": bool(torch.equal(old[1], new[1])),
                }
                result["rotations"].append(row)
                print("rotation", row, flush=True)
                del data, old, new
                if not checker[0] or not row["vectors_bitwise"] or not row["values_bitwise"]:
                    break
    result["promote"] = bool(
        len(result["rotations"]) == len(CASES) * len(ROTATIONS)
        and all(
            row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"]
            for row in result["rotations"]
        )
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "log_speedup_sum": log_gain,
        "projected_full13_geomean_factor": result["projected_full13_geomean_factor"],
        "decision": result["decision"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
