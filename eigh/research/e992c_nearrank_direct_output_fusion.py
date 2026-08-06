"""E992c: write nearrank merge GEMMs directly into their final column slices."""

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
EXPECTED = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992c_nearrank_direct_output_fusion_74d6b9f3.json"
ORIGINAL_POSITIVE = sub.nearrank_positive768_candidate
ORIGINAL_OUTER = sub.nearrank1024_qr_candidate
ROTATIONS = (17, 5907, 99173, 20260703)


POSITIVE_OLD = '''    child_low = child_basis[:, :, :child_rank] @ grand_vectors[:child_batch]
    child_high = child_basis[:, :, child_rank:] @ grand_vectors[child_batch:]
    child_vectors = torch.cat((child_low, child_high), dim=-1)
    child_values = torch.cat(
        (grand_values[:child_batch], grand_values[child_batch:]), dim=-1
    )
    # Never materialize block-diagonal matrices containing 50% zeros.
    low = basis[:, :, :rank] @ child_vectors[:batch]
    high = basis[:, :, rank:] @ child_vectors[batch:]
    vectors = torch.cat((low, high), dim=-1)
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
'''


POSITIVE_NEW = '''    child_vectors = torch.empty_like(child_basis)
    torch.bmm(
        child_basis[:, :, :child_rank],
        grand_vectors[:child_batch],
        out=child_vectors[:, :, :child_rank],
    )
    torch.bmm(
        child_basis[:, :, child_rank:],
        grand_vectors[child_batch:],
        out=child_vectors[:, :, child_rank:],
    )
    # Write both root halves directly into their final column slices.  This
    # keeps the same two GEMMs but removes child/root CatArray copies.
    vectors = torch.empty_like(basis)
    torch.bmm(
        basis[:, :, :rank],
        child_vectors[:batch],
        out=vectors[:, :, :rank],
    )
    torch.bmm(
        basis[:, :, rank:],
        child_vectors[batch:],
        out=vectors[:, :, rank:],
    )
    values = torch.empty((batch, n), device=matrix.device)
    values[:, :child_rank] = grand_values[:batch]
    values[:, child_rank:rank] = grand_values[child_batch:child_batch + batch]
    values[:, rank:rank + child_rank] = grand_values[batch:child_batch]
    values[:, rank + child_rank:] = grand_values[child_batch + batch:]
'''


OUTER_OLD = '''    vectors = torch.cat((null, positive @ rotation), dim=-1)
'''


OUTER_NEW = '''    vectors = torch.empty_like(matrix)
    vectors[:, :, :nullity] = null
    torch.bmm(
        positive,
        rotation,
        out=vectors[:, :, nullity:],
    )
'''


def make_variant(original, old, new, old_name, new_name):
    source = inspect.getsource(original)
    if source.count(old) != 1:
        raise RuntimeError(f"fusion anchor changed: {old_name}")
    source = source.replace(
        f"def {old_name}(", f"def {new_name}(", 1
    ).replace(old, new, 1)
    exec(source, sub.__dict__)
    return sub.__dict__[new_name]


POSITIVE = make_variant(
    ORIGINAL_POSITIVE,
    POSITIVE_OLD,
    POSITIVE_NEW,
    "nearrank_positive768_candidate",
    "_e992c_nearrank_positive_direct_output",
)
OUTER = make_variant(
    ORIGINAL_OUTER,
    OUTER_OLD,
    OUTER_NEW,
    "nearrank1024_qr_candidate",
    "_e992c_nearrank_outer_direct_output",
)


@contextmanager
def patched(label):
    if label in ("positive", "both"):
        sub.nearrank_positive768_candidate = POSITIVE
    if label == "both":
        sub.nearrank1024_qr_candidate = OUTER
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = ORIGINAL_POSITIVE
        sub.nearrank1024_qr_candidate = ORIGINAL_OUTER


def matrix(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def call(data, label):
    with patched(label):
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


def paired(data, label, pairs=24):
    functions = {
        "production": lambda: call(data, "production"),
        "candidate": lambda: call(data, label),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix()
    variants = {}
    eligible = []
    for label in ("positive", "both"):
        output = call(data, label)
        checker = list(check_implementation(data, output))
        del output
        timing = paired(data, label) if checker[0] else None
        variants[label] = {"checker": checker, "timing": timing, "rotations": []}
        if (
            timing is not None
            and timing["median_paired_saving_ms"] >= 0.30
            and timing["wins"] >= 18
        ):
            eligible.append(label)
        print(label, checker, timing, flush=True)
    selected = max(
        eligible,
        key=lambda label: variants[label]["timing"]["median_paired_saving_ms"],
        default=None,
    )
    if selected is not None:
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output = call(rotated, selected)
            row = {
                "global_seed": rotation,
                "checker": list(check_implementation(rotated, output)),
            }
            variants[selected]["rotations"].append(row)
            print(rotation, row, flush=True)
            del rotated, output
    result = {
        "experiment": "E992c nearrank direct-output merge fusion",
        "submission_sha256": digest,
        "variants": variants,
        "selected": selected,
        "decision": bool(
            selected is not None
            and len(variants[selected]["rotations"]) == len(ROTATIONS)
            and all(row["checker"][0] for row in variants[selected]["rotations"])
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
