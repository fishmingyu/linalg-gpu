"""E1049: test the owned inverse+GEMM CQR192 asset in mixed512 lowrank."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "03bf77b4099c3245b0ce5825d283994606abd717e7ede7c669943c93b243de04"
OUTPUT = ROOT / "results/e1049_mixed512_lowrank_cqr192_inverse_03bf77b4.json"
ORIGINAL_CQR = sub._rankdef_cqr192
ORIGINAL_LOW = sub._e212_mixed_lowrank512


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def inverse_cqr(matrix, *, ridge=1.0e-6, gram_precision="highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    identity = torch.eye(192, device=matrix.device, dtype=matrix.dtype)
    identity = identity.expand(matrix.shape[0], -1, -1).clone()
    inverse_transpose = sub._rankdef_right_solve192(identity, lower)
    torch.set_float32_matmul_precision("highest")
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def schedule(selected: tuple[int, ...]):
    state = {"call": 0}

    def cqr(matrix, *, ridge=1.0e-6, gram_precision="highest"):
        index = state["call"]
        state["call"] += 1
        fn = inverse_cqr if index in selected else ORIGINAL_CQR
        return fn(matrix, ridge=ridge, gram_precision=gram_precision)

    sub._rankdef_cqr192 = cqr
    try:
        yield state
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR


def call_low(data, selected: tuple[int, ...]):
    with schedule(selected) as state:
        output = ORIGINAL_LOW(data)
    return output, state["call"]


def call_parent(data, selected: tuple[int, ...]):
    with schedule(selected) as state:
        output = sub.custom_kernel(data)
    return output, state["call"]


def elapsed(fn) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(old, new, repeats=20):
    for fn in (old, new, new, old):
        value = fn()
        del value
    rows = []
    for index in range(repeats):
        order = (("base", old), ("candidate", new))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "repeats": repeats,
        "rows": rows,
    }


@torch.no_grad()
def capture_lowrank(parent):
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_LOW(matrix)

    sub._e212_mixed_lowrank512 = capture
    try:
        sub.custom_kernel(parent)
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} lowrank batches")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    parent = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    lowrank = capture_lowrank(parent)
    variants = {}
    choices = {
        "first": (0,),
        "second": (1,),
        "third": (2,),
        "first_second": (0, 1),
        "first_third": (0, 2),
        "second_third": (1, 2),
        "all": (0, 1, 2),
    }
    for name, selected in choices.items():
        output, calls = call_low(lowrank, selected)
        checker = list(check_implementation(lowrank, output))
        timing = None
        if checker[0] and calls == 3:
            timing = paired(
                lambda: call_low(lowrank, ())[0],
                lambda s=selected: call_low(lowrank, s)[0],
                16,
            )
        variants[name] = {
            "schedule": selected,
            "calls": calls,
            "checker": checker,
            "timing": timing,
        }
        print(name, variants[name], flush=True)
    eligible = [
        name for name, row in variants.items()
        if row["timing"] is not None
        and row["timing"]["paired_saving_median_ms"] > 0.08
        and row["timing"]["wins"] >= 12
    ]
    selected_name = max(
        eligible,
        key=lambda name: variants[name]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    parent_result = None
    if selected_name is not None:
        selected = tuple(variants[selected_name]["schedule"])
        output, calls = call_parent(parent, selected)
        parent_result = {
            "calls": calls,
            "checker": list(check_implementation(parent, output)),
        }
        if parent_result["checker"][0]:
            parent_result["timing"] = paired(
                lambda: call_parent(parent, ())[0],
                lambda: call_parent(parent, selected)[0],
                20,
            )
    result = {
        "experiment": "E1049 mixed512 lowrank CQR192 inverse",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "lowrank_shape": list(lowrank.shape),
        "variants": variants,
        "selected": selected_name,
        "parent": parent_result,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "selected": selected_name,
        "parent": parent_result,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
