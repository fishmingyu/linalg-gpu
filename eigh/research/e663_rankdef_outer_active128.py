"""Screen a 512x128 complete QR at rankdef512's large outer batch."""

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
from research.e654_mixed512_outer_active128 import active512x128
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "01271398adc0106bc054eda26619faa6b873090ad28fd8960c9de53296954c6a"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._rankdef_eigh_512_guarded


def build_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _rankdef_eigh_512_guarded(",
        "def _e663_rankdef_eigh_512_guarded(",
        1,
    )
    old = '''        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            else:
                null = _rankdef_cqr128(
                    null,
                    ridge=1.0e-7,
                    gram_precision="high",
                )

        positive = _rankdef_householder_complement(null)
'''
    new = '''        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            elif checkpoint == 1:
                null = _rankdef_cqr128(
                    null,
                    ridge=1.0e-7,
                    gram_precision="high",
                )

        complete = _e663_active512x128(null.contiguous())
        null = complete[:, :, :128]
        positive = complete[:, :, 128:]
'''
    if source.count(old) != 1:
        raise RuntimeError("rankdef outer split anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e663_active512x128"] = active512x128
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e663_rankdef_eigh_512_guarded"]


CANDIDATE = build_candidate()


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
def variant(candidate):
    sub._rankdef_eigh_512_guarded = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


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
        "experiment": "E663 rankdef512 outer active128 complete QR",
        "source_hash": EXPECTED_HASH,
        "actual_check": actual_check,
        "rotations": rotations,
        "all_pass": all_pass,
        "parent32": timing,
        "promote": bool(
            all_pass
            and timing is not None
            and timing["paired_saving_ms"] > 0.3
            and timing["wins"] >= 24
        ),
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e663_rankdef_outer_active128.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "all_pass": all_pass,
        "parent32": timing,
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
