"""Pair the first four reflector nodes in dense1024 complete-QR replay."""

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
EXPECTED_HASH = "e36a4fafb0f4920d1101f9b76b06a7835a5d5d06f683aae2536933a7aab52949"
ORIGINAL = sub.compact_wy_orthogonalize_1024x384
MODE = None


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 75342
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


def clone():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def compact_wy_orthogonalize_1024x384(",
        "def e670_compact_wy(",
        1,
    )
    begin = source.index("    if paired_replay and trailing_node is None:")
    end = source.index("    first_replay = True", begin)
    replacement = '''    if paired_replay == "first":
        nodes = [(0, first[0], first[1])] + list(second[2])
    elif paired_replay == "second":
        nodes = list(first[2]) + [(192, second[0], second[1])]
    else:
        nodes = list(first[2] + second[2])
    if trailing_node is not None:
        nodes.append((384, trailing_node[0], trailing_node[2]))
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e670_compact_wy"]


PAIRED = clone()


def candidate_compact(*args, **kwargs):
    if args[1].shape[-1] == 512 and kwargs.get("complete", False):
        kwargs["paired_replay"] = MODE
    return PAIRED(*args, **kwargs)


@contextlib.contextmanager
def variant(candidate):
    global MODE
    MODE = candidate
    sub.compact_wy_orthogonalize_1024x384 = candidate_compact if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, candidate, pairs=32):
    old = lambda: parent(matrix, False); new = lambda: parent(matrix, candidate)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new)) if index % 2 == 0 else (("new", new), ("old", old))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        production.append(row["old"]); trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "production_ms": statistics.median(production),
        "candidate_ms": statistics.median(trial),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": trial,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    seeds = (
        None, 17, 5907, 99173, 20260703, 1, 2, 3,
        31, 255, 1024, 65535, 65536, 99991, 424242,
    )
    checks = {}
    timings = {}
    for candidate in ("first",):
        rows = []
        for seed in seeds:
            matrix = matrix_for(seed)
            try:
                output = parent(matrix, candidate)
                checker = check_implementation(matrix, output)
            except torch.linalg.LinAlgError as error:
                checker = (False, str(error))
            rows.append({"seed": seed, "checker": checker})
            print(candidate, seed, checker, flush=True)
            if not checker[0]:
                break
        checks[candidate] = rows
        if len(rows) == len(seeds) and all(row["checker"][0] for row in rows):
            timings[candidate] = paired(matrix_for(), candidate)
            print(candidate, timings[candidate], flush=True)
    result = {
        "experiment": "E670 dense1024 paired complete-QR replay",
        "source_hash": EXPECTED_HASH,
        "checks": checks,
        "parent32": timings,
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e670_dense1024_paired_complete_replay.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
