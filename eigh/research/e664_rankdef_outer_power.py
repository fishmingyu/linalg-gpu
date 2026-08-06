"""Reduce redundant initial projector squarings in rankdef512 outer split."""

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
EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._rankdef_eigh_512_guarded


def clone(iterations):
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _rankdef_eigh_512_guarded(",
        f"def _e664_rankdef_outer_power{iterations}(",
        1,
    )
    old = "        for _ in range(5):\n            projector = projector @ projector"
    new = f"        for _ in range({iterations}):\n            projector = projector @ projector"
    if source.count(old) != 1:
        raise RuntimeError("rankdef projector-power anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"_e664_rankdef_outer_power{iterations}"]


CANDIDATES = {iterations: clone(iterations) for iterations in (3, 4)}


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770003
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@contextlib.contextmanager
def variant(iterations):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if iterations == 5 else CANDIDATES[iterations]
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


@torch.no_grad()
def parent(matrix, iterations):
    with variant(iterations):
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


def paired(production, candidate, pairs):
    production(); candidate(); candidate(); production()
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        order = (("old", production), ("new", candidate)) if index % 2 == 0 else (("new", candidate), ("old", production))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        old.append(row["old"]); new.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(old),
        "candidate_ms": statistics.median(new),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": old,
        "candidate_samples": new,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    screens = {}
    for iterations in (3, 4):
        output = parent(actual, iterations)
        checker = check_implementation(actual, output)
        screens[str(iterations)] = {"actual": checker, "rotations": []}
        if checker[0]:
            for seed in ROTATIONS:
                matrix = matrix_for(seed)
                output = parent(matrix, iterations)
                local = check_implementation(matrix, output)
                screens[str(iterations)]["rotations"].append({"seed": seed, "checker": local})
                print(iterations, seed, local, flush=True)
                if not local[0]:
                    break
    passing = [
        iterations for iterations in (3, 4)
        if screens[str(iterations)]["actual"][0]
        and len(screens[str(iterations)]["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] for row in screens[str(iterations)]["rotations"])
    ]
    # Power-3 is deliberately over-aggressive: the final certificate sends
    # essentially the whole batch to the exact fallback.  Time power-4
    # explicitly; it is the only performance candidate left after screening.
    best = 4 if 4 in passing else None
    timing = None
    if best is not None:
        timing = paired(
            lambda: parent(actual, 5),
            lambda: parent(actual, best),
            32,
        )
    result = {
        "experiment": "E664 rankdef outer projector power",
        "source_hash": EXPECTED_HASH,
        "screens": screens,
        "best": best,
        "parent32": timing,
        "promote": bool(
            best is not None and timing is not None
            and timing["paired_saving_ms"] > 0.3
            and timing["wins"] >= 24
        ),
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e665_rankdef_outer_power4.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({"best": best, "timing": timing, "promote": result["promote"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
