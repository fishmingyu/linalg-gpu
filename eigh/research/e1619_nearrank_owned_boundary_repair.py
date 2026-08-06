"""E1619: repair the owned positive768 output without full Q/L clones."""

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
EXPECTED = "71ea1cef48cdd8dc56a6169fc39588eba92a5c23be6e74ce2b5f607b250e2e60"
OUTPUT = ROOT / "results/e1619_nearrank_owned_boundary_repair.json"
ORIGINAL = sub.nearrank_positive768_candidate
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def make_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def nearrank_positive768_candidate (",
        "def e1619_nearrank_positive768_candidate (",
        1,
    )
    old = """    vectors =vectors .clone ()
    values =values .clone ()
    vectors [:,:,begin :end ]=window @rotation """
    new = """    vectors [:,:,begin :end ]=window @rotation """
    if source.count(old) != 1:
        raise RuntimeError("positive768 repair clone anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e1619_nearrank_positive768_candidate"]


CANDIDATE = make_candidate()


@contextmanager
def patched(enabled: bool):
    sub.nearrank_positive768_candidate = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = ORIGINAL


def make_data(rotation: int | None = None):
    seed = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(seed), "nearrank"
    )


@torch.no_grad()
def run(data, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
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


def paired(data, pairs: int = 48):
    functions = {
        "production": lambda: run(data, False),
        "owned": lambda: run(data, True),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["owned"])
    return {
        "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = make_data()
    before = data.clone()
    production = run(data, False)
    candidate = run(data, True)
    result = {
        "experiment": "E1619 nearrank positive768 owned boundary repair",
        "submission_sha256": digest,
        "checker": list(check_implementation(data, candidate)),
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "input_unchanged": bool(torch.equal(data, before)),
        "timing": paired(data),
        "rotations": [],
    }
    print({key: result[key] for key in result if key not in ("rotations",)}, flush=True)
    if (
        result["checker"][0]
        and result["vectors_bitwise"]
        and result["values_bitwise"]
        and result["input_unchanged"]
        and result["timing"]["paired_saving_median_ms"] >= 0.05
    ):
        for rotation in ROTATIONS:
            local = make_data(rotation)
            base = run(local, False)
            output = run(local, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(local, output)),
                "vectors_bitwise": bool(torch.equal(base[0], output[0])),
                "values_bitwise": bool(torch.equal(base[1], output[1])),
            }
            result["rotations"].append(row)
            print("rotation", row, flush=True)
            del local, base, output
    result["decision"] = (
        "PROMOTE"
        if len(result["rotations"]) == len(ROTATIONS)
        and all(
            row["checker"][0]
            and row["vectors_bitwise"]
            and row["values_bitwise"]
            for row in result["rotations"]
        )
        else "NO_GO"
    )
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__":
    main()
