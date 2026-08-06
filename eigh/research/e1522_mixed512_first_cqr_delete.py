"""E1522: delete only the first range CQR before later normalized filters."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "6ff59f82981f9d5e80fec15557d5c9fa41f17ccaf28041472b46dc876281215c"
OUTPUT = ROOT / "results/e1522_mixed512_first_cqr_delete.json"
ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_128 = sub._rankdef_cqr128
ORIGINAL_192 = sub._rankdef_cqr192
CONFIGS = {
    "skip128_first": (True, False),
    "skip192_first": (False, True),
    "skip_both_first": (True, True),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def configured(config):
    skip128, skip192 = config
    counts = [0, 0]

    def cqr128(matrix, **kwargs):
        index = counts[0]
        counts[0] += 1
        return matrix if skip128 and index == 0 else ORIGINAL_128(matrix, **kwargs)

    def cqr192(matrix, **kwargs):
        index = counts[1]
        counts[1] += 1
        return matrix if skip192 and index == 0 else ORIGINAL_192(matrix, **kwargs)

    sub._rankdef_cqr128, sub._rankdef_cqr192 = cqr128, cqr192
    try:
        yield
    finally:
        sub._rankdef_cqr128, sub._rankdef_cqr192 = ORIGINAL_128, ORIGINAL_192


@torch.no_grad()
def lowrank(data, config):
    calls = []
    original_eigh = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        with configured(config):
            output = ORIGINAL_LOW(data)
    finally:
        torch.linalg.eigh = original_eigh
    return output, calls


@torch.no_grad()
def lowrank_plain(data, config):
    with configured(config):
        return ORIGINAL_LOW(data)


@contextmanager
def patched_parent(config):
    sub._e212_mixed_lowrank512 = lambda data: lowrank_plain(data, config)
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


@torch.no_grad()
def parent(data, config):
    with patched_parent(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture(data):
    captured = []

    def wrapped(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_LOW(matrix)

    sub._e212_mixed_lowrank512 = wrapped
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW
    return captured[0]


def paired(a, b, pairs=24):
    aa, bb, savings = [], [], []
    for _ in range(5):
        a(); b()
    torch.cuda.synchronize()
    for index in range(pairs):
        order = (("a", a), ("b", b)) if index % 2 == 0 else (("b", b), ("a", a))
        local = {}
        for name, fn in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); fn(); end.record(); end.synchronize()
            local[name] = float(begin.elapsed_time(end))
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
    }


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    full = mixed()
    route = capture(full)
    baseline, baseline_calls = lowrank(route, (False, False))
    variants = {}
    for name, config in CONFIGS.items():
        output, calls = lowrank(route, config)
        row = {
            "checker": list(check_implementation(route, output)),
            "exact_calls": calls,
            "q_max_abs": float((output[0] - baseline[0]).abs().max()),
            "l_max_abs": float((output[1] - baseline[1]).abs().max()),
        }
        if row["checker"][0] and calls == baseline_calls:
            row["route_timing"] = paired(
                lambda: lowrank(route, (False, False))[0],
                lambda c=config: lowrank(route, c)[0],
            )
        variants[name] = row
        print(name, row, flush=True)
    eligible = [
        (name, row) for name, row in variants.items()
        if row.get("route_timing", {}).get("paired_saving_median_ms", 0) > 0.1
    ]
    selected = max(eligible, key=lambda x: x[1]["route_timing"]["paired_saving_median_ms"], default=None)
    parent_result, rotations = None, []
    if selected:
        name, row = selected
        config = CONFIGS[name]
        candidate = parent(full, config)
        parent_result = {
            "selected": name,
            "checker": list(check_implementation(full, candidate)),
            "timing": paired(
                lambda: parent(full, (False, False)),
                lambda: parent(full, config),
                32,
            ),
        }
        for rotation in (17, 5907, 99173, 20260703, 1, 2, 3, 314159):
            data = mixed(rotation)
            output = parent(data, config)
            item = {"rotation": rotation, "checker": list(check_implementation(data, output))}
            rotations.append(item)
            print(item, flush=True)
    result = {
        "experiment": "E1522 mixed512 first CQR deletion",
        "submission_sha256": EXPECTED,
        "route_shape": list(route.shape),
        "variants": variants,
        "parent": parent_result,
        "rotations": rotations,
        "decision": "PROMOTION_CANDIDATE" if (
            parent_result is not None and parent_result["checker"][0]
            and parent_result["timing"]["paired_saving_median_ms"] >= 0.15
            and parent_result["timing"]["wins"] >= 24
            and all(x["checker"][0] for x in rotations)
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
