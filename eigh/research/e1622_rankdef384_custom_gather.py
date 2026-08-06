"""E1622: replace rankdef512's batch640 generic n384 gather."""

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
EXPECTED = "27282af13b083bb3aeab3c1491b1c706d3c4f13634fbb84dfb573f76bd785319"
OUTPUT = ROOT / "results/e1622_rankdef384_custom_gather.json"
ORIGINAL = sub._rankdef_positive384_fast
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def make_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_positive384_fast (", "def e1622_rankdef_positive384_fast (", 1
    )
    old = "vectors =vectors .gather (2 ,order [:,None ,:].expand (-1 ,384 ,-1 ))"
    new = "vectors =_e160_gather_columns (vectors ,order )"
    if source.count(old) != 1: raise RuntimeError("rankdef gather anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__); exec(source, namespace)
    return namespace["e1622_rankdef_positive384_fast"]


CANDIDATE = make_candidate()


@contextmanager
def patched(enabled):
    sub._rankdef_positive384_fast = CANDIDATE if enabled else ORIGINAL
    try: yield
    finally: sub._rankdef_positive384_fast = ORIGINAL


def make_data(rotation=None):
    seed = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(seed), "rankdef")


@torch.no_grad()
def run(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(data, pairs=64):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for function in functions.values(): function()
    torch.cuda.synchronize(); samples = {name: [] for name in functions}; savings = []
    for index in range(pairs):
        sequence = tuple(functions) if index % 2 == 0 else tuple(reversed(functions)); row = {}
        for name in sequence:
            row[name] = elapsed(functions[name]); samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {"medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    data = make_data(); before = data.clone(); production = run(data, False); candidate = run(data, True)
    result = {"experiment": "E1622 rankdef384 custom square gather", "submission_sha256": digest,
              "checker": list(check_implementation(data, candidate)),
              "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
              "values_bitwise": bool(torch.equal(production[1], candidate[1])),
              "input_unchanged": bool(torch.equal(data, before)), "timing": paired(data), "rotations": []}
    print({key: value for key, value in result.items() if key != "rotations"}, flush=True)
    if result["checker"][0] and result["vectors_bitwise"] and result["values_bitwise"] and result["input_unchanged"] and result["timing"]["paired_saving_median_ms"] >= 0.06:
        for rotation in ROTATIONS:
            local = make_data(rotation); baseline = run(local, False); output = run(local, True)
            row = {"rotation": rotation, "checker": list(check_implementation(local, output)),
                   "vectors_bitwise": bool(torch.equal(baseline[0], output[0])),
                   "values_bitwise": bool(torch.equal(baseline[1], output[1]))}
            result["rotations"].append(row); print("rotation", row, flush=True)
            del local, baseline, output
    result["decision"] = "PROMOTE" if len(result["rotations"]) == len(ROTATIONS) and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"]) else "NO_GO"
    result["submission_modified"] = False; OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__": main()
