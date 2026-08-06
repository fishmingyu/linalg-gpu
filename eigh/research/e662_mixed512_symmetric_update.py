"""Route-local symmetric dense-to-B32 update for mixed512 exact rows."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "01271398adc0106bc054eda26619faa6b873090ad28fd8960c9de53296954c6a"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._mixed512_owned_exact_packed


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _mixed512_owned_exact_packed(",
        "def _e662_mixed512_owned_exact_packed(",
        1,
    )
    old = '''        reduced, panels = dense_to_band32(
            dense_exact, precision="tf32x3"
        )'''
    new = '''        reduced, panels = dense_to_band32(
            dense_exact,
            precision="tf32x3",
            symmetric_update=True,
        )'''
    if source.count(old) != 1:
        raise RuntimeError("mixed512 exact reduction anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e662_mixed512_owned_exact_packed"]


CANDIDATE = build_candidate()


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770001
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@contextlib.contextmanager
def variant(candidate):
    sub._mixed512_owned_exact_packed = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._mixed512_owned_exact_packed = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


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


def paired(functions, pairs):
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
        savings.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    output = parent(actual, True)
    actual_check = check_implementation(actual, output)
    rotations = []
    if actual_check[0]:
        for seed in ROTATIONS:
            matrix = matrix_for(seed)
            output = parent(matrix, True)
            checker = check_implementation(matrix, output)
            rotations.append({"seed": seed, "checker": checker})
            print(seed, checker, flush=True)
    all_pass = bool(
        actual_check[0]
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"][0] for row in rotations)
    )
    timing = None
    if all_pass:
        timing = paired(
            {
                "production": lambda: parent(actual, False),
                "candidate": lambda: parent(actual, True),
            },
            32,
        )
    result = {
        "experiment": "E662 mixed512 symmetric exact update",
        "source_hash": EXPECTED_HASH,
        "actual_check": actual_check,
        "rotations": rotations,
        "all_pass": all_pass,
        "parent32": timing,
        "promote": bool(
            all_pass
            and timing is not None
            and timing["paired_saving_ms"] > 0.2
            and timing["wins"] >= 24
        ),
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e662_mixed512_symmetric_update.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "all_pass": all_pass,
        "parent32": timing,
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
