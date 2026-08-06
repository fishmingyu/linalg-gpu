"""E1512: ablate individual CQR checkpoints in E1500 mixed512 lowrank."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1512_mixed512_lowrank_cqr_ablation.json"
ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_128 = sub._rankdef_cqr128
ORIGINAL_192 = sub._rankdef_cqr192
CONFIGS = {
    "baseline": ((), ()),
    "skip128_1": ((1,), ()),
    "skip128_2": ((2,), ()),
    "skip192_1": ((), (1,)),
    "skip192_2": ((), (2,)),
    "skip128_1_192_1": ((1,), (1,)),
    "skip128_2_192_1": ((2,), (1,)),
    "skip128_1_192_2": ((1,), (2,)),
}


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def configured(config):
    skip128, skip192 = config
    count128 = 0
    count192 = 0

    def cqr128(matrix, **kwargs):
        nonlocal count128
        index = count128
        count128 += 1
        if index in skip128:
            return sub.normalize_columns_(matrix)
        return ORIGINAL_128(matrix, **kwargs)

    def cqr192(matrix, **kwargs):
        nonlocal count192
        index = count192
        count192 += 1
        if index in skip192:
            return sub.normalize_columns_(matrix)
        return ORIGINAL_192(matrix, **kwargs)

    sub._rankdef_cqr128 = cqr128
    sub._rankdef_cqr192 = cqr192
    try:
        yield
    finally:
        sub._rankdef_cqr128 = ORIGINAL_128
        sub._rankdef_cqr192 = ORIGINAL_192


@torch.no_grad()
def lowrank(data, config):
    with configured(config):
        return ORIGINAL_LOW(data)


@contextmanager
def patched_parent(config):
    def replacement(data):
        return lowrank(data, config)
    sub._e212_mixed_lowrank512 = replacement
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


@torch.no_grad()
def parent(data, config):
    with patched_parent(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_lowrank(data):
    values = []

    def wrapped(matrix):
        values.append(matrix.detach().clone())
        return ORIGINAL_LOW(matrix)

    sub._e212_mixed_lowrank512 = wrapped
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW
    if len(values) != 1:
        raise RuntimeError(len(values))
    return values[0]


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = mixed()
    route = capture_lowrank(data)
    baseline = lowrank(route, CONFIGS["baseline"])
    variants = {}
    for name, config in CONFIGS.items():
        output = lowrank(route, config)
        checker = check_implementation(route, output)
        row = {
            "config": [list(config[0]), list(config[1])],
            "checker": list(checker),
            "q_max_abs": float((baseline[0] - output[0]).abs().amax()),
            "l_max_abs": float((baseline[1] - output[1]).abs().amax()),
        }
        if name != "baseline" and checker[0]:
            row["timing"] = paired(
                lambda: lowrank(route, CONFIGS["baseline"]),
                lambda config=config: lowrank(route, config),
                16,
            )
        variants[name] = row
        del output
        print(name, json.dumps(row, indent=2), flush=True)

    passing = [
        (name, row) for name, row in variants.items()
        if name != "baseline" and row["checker"][0]
    ]
    selected = max(
        passing,
        key=lambda item: item[1]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    parent_result = None
    rotations = []
    if selected is not None and selected[1]["timing"]["paired_saving_median_ms"] >= 0.20:
        selected_name = selected[0]
        selected_config = CONFIGS[selected_name]
        candidate = parent(data, selected_config)
        parent_check = check_implementation(data, candidate)
        parent_result = {
            "selected": selected_name,
            "checker": list(parent_check),
        }
        if parent_check[0]:
            parent_result["timing"] = paired(
                lambda: parent(data, CONFIGS["baseline"]),
                lambda: parent(data, selected_config),
                24,
            )
            for rotation in (17, 5907, 99173, 20260703):
                rotated = mixed(rotation)
                check = check_implementation(rotated, parent(rotated, selected_config))
                rotations.append({"rotation": rotation, "checker": list(check)})
                print("rotation", rotation, check, flush=True)
        print("parent", json.dumps(parent_result, indent=2), flush=True)

    result = {
        "experiment": "E1512 mixed512 lowrank CQR checkpoint ablation",
        "submission_sha256": EXPECTED,
        "route_shape": list(route.shape),
        "variants": variants,
        "selected": selected[0] if selected is not None else None,
        "parent": parent_result,
        "rotations": rotations,
        "decision": "PROMOTE" if (
            parent_result is not None
            and parent_result["checker"][0]
            and parent_result.get("timing", {}).get("paired_saving_median_ms", 0.0) >= 0.30
            and all(row["checker"][0] for row in rotations)
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
