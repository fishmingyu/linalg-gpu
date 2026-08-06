"""Reuse the promoted small active complete-QR in mixed512 low-rank splits."""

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
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_ROOT = sub._e212_mixed_lowrank_root_split
ORIGINAL_CHILD = sub._e212_mixed_lowrank_child_split


def clone(function, name, old, new):
    source = inspect.getsource(function)
    declaration = f"def {function.__name__}("
    if source.count(declaration) != 1 or source.count(old) != 1:
        raise RuntimeError(f"anchor drift in {function.__name__}")
    source = source.replace(declaration, f"def {name}(", 1).replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


ROOT_OLD = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="highest"
            )
        else:
            low = normalize_columns_(low)
    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
'''
ROOT_NEW = '''    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = normalize_columns_(low)
    basis = _rankdef_small_active_complete(low.contiguous())
'''
CHILD_OLD = '''    for _ in range(3):
        low = _rankdef_cqr96(
            operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )
    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
'''
CHILD_NEW = '''    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = _rankdef_cqr96(
                low,
                ridge=1.0e-6,
                gram_precision="high",
            )
    basis = _rankdef_small_active_complete(low.contiguous())
'''


CANDIDATE_ROOT = clone(
    ORIGINAL_ROOT, "_e653_root", ROOT_OLD, ROOT_NEW
)
CANDIDATE_CHILD = clone(
    ORIGINAL_CHILD, "_e653_child", CHILD_OLD, CHILD_NEW
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770001
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


def lowrank_group(data):
    mask = sub.mixed_profile_masks(data)["lowrank"]
    return data[mask].contiguous(), int(mask.sum().item())


@contextlib.contextmanager
def variant(candidate):
    sub._e212_mixed_lowrank_root_split = (
        CANDIDATE_ROOT if candidate else ORIGINAL_ROOT
    )
    sub._e212_mixed_lowrank_child_split = (
        CANDIDATE_CHILD if candidate else ORIGINAL_CHILD
    )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank_root_split = ORIGINAL_ROOT
        sub._e212_mixed_lowrank_child_split = ORIGINAL_CHILD


@torch.no_grad()
def stage(matrix, candidate):
    with variant(candidate):
        return sub._e212_mixed_lowrank512(matrix)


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
    data = matrix_for()
    lowrank, count = lowrank_group(data)
    candidate_stage = stage(lowrank, True)
    candidate_parent = parent(data, True)
    result = {
        "experiment": "E653 mixed512 lowrank active complete QR",
        "source_hash": EXPECTED_HASH,
        "count": count,
        "checks": {
            "stage": check_implementation(lowrank, candidate_stage),
            "parent": check_implementation(data, candidate_parent),
        },
        "stage24": paired(
            {
                "production": lambda: stage(lowrank, False),
                "candidate": lambda: stage(lowrank, True),
            },
            24,
        ),
        "parent32": None,
        "rotations": [],
    }
    if all(check[0] for check in result["checks"].values()):
        for seed in ROTATIONS:
            rotated = matrix_for(seed)
            local, local_count = lowrank_group(rotated)
            stage_output = stage(local, True)
            parent_output = parent(rotated, True)
            row = {
                "seed": seed,
                "count": local_count,
                "stage": check_implementation(local, stage_output),
                "parent": check_implementation(rotated, parent_output),
            }
            result["rotations"].append(row)
            print(seed, row, flush=True)
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(
            row["stage"][0] and row["parent"][0]
            for row in result["rotations"]
        )
    )
    if rotations_ok and result["stage24"]["paired_saving_ms"] > 0.2:
        result["parent32"] = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            32,
        )
    result["promote"] = bool(
        rotations_ok
        and result["parent32"] is not None
        and result["parent32"]["paired_saving_ms"] > 0.2
        and result["parent32"]["wins"] >= 24
    )
    result["source_hash_after"] = source_hash()
    (ROOT / "results/e653_mixed512_active_complete.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "stage": result["stage24"],
        "parent": result["parent32"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
