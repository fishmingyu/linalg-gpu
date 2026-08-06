"""E869: two-stage tensor-heavy n320 eigensolver in mixed512's pooled leaf.

Replace the scalar single-CTA dense-to-tridiagonal reduction for the actual
331 projected n320 leaves by blocked dense-to-B32 QR/GEMM, owned B32-to-tri,
twisted solve, and the existing two replay levels.  Test both full and
symmetric trailing updates in the real parent context.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e869_mixed512_twostage_n320_ca34738d.json"
ORIGINAL = sub.owned_eigh_n320
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
NAME = "e869_band32_n320_cluster2"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def second_kernel():
    old = sub._E150_N352_CLUSTER2_NAME
    source = (
        sub._e150_n352_cluster2_source()
        .replace(old, NAME)
        .replace("constexpr int n = 352;", "constexpr int n = 320;")
        .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 10;")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def two_stage(matrix: torch.Tensor, *, symmetric: bool):
    band, panels = sub.dense_to_band32(
        matrix,
        precision="tf32x3",
        symmetric_update=symmetric,
    )
    tridiagonal = band.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 320, 10, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    second_kernel().launch(
        (matrix.shape[0] * 2, 1, 1),
        (1024, 1, 1),
        (tridiagonal, reflectors),
    )
    vectors, values = sub.tridiag_twisted320(tridiagonal)
    vectors = sub.band32_backtransform_n320(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


CANDIDATES = {
    "full": lambda matrix: two_stage(matrix, symmetric=False),
    "symmetric": lambda matrix: two_stage(matrix, symmetric=True),
}


@contextmanager
def patched(label: str | None):
    sub.owned_eigh_n320 = ORIGINAL if label is None else CANDIDATES[label]
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def capture_leaf(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach())
        return ORIGINAL(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one pooled n320 leaf, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def run(data: torch.Tensor, label: str | None) -> dict:
    original = torch.linalg.eigh
    calls = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 512:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        with patched(label):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "fallbacks": calls,
    }


def elapsed(function) -> float:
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


def paired(functions: dict[str, object], pairs: int) -> dict:
    names = tuple(functions)
    for name in names:
        functions[name]()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {"medians_ms": medians, "samples_ms": samples}


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    projected = capture_leaf(actual)
    print("projected", tuple(projected.shape), flush=True)
    stage = paired(
        {
            "production": lambda: ORIGINAL(projected),
            **{
                label: (lambda name=label: CANDIDATES[name](projected))
                for label in CANDIDATES
            },
        },
        pairs=12,
    )
    print("stage", stage["medians_ms"], flush=True)
    baseline = run(actual, None)
    screens = {}
    for label in CANDIDATES:
        candidate = run(actual, label)
        safe = bool(
            candidate["checker"][0]
            and candidate["finite"]
            and candidate["fallbacks"] == baseline["fallbacks"]
        )
        screens[label] = {"safe": safe, "candidate": candidate}
        print(label, screens[label], flush=True)
    survivors = [label for label, row in screens.items() if row["safe"]]
    parent_micro = {}
    for label in survivors:
        result = paired(
            {
                "production": lambda: run_parent(actual, None),
                "candidate": lambda name=label: run_parent(actual, name),
            },
            pairs=8,
        )
        base = result["samples_ms"]["production"]
        new = result["samples_ms"]["candidate"]
        result["paired_saving_median_ms"] = statistics.median(
            old - candidate for old, candidate in zip(base, new)
        )
        parent_micro[label] = result
    selected = None
    if survivors:
        selected = max(
            survivors,
            key=lambda label: parent_micro[label]["paired_saving_median_ms"],
        )
    rotations = []
    all_safe = selected is not None
    if selected is not None:
        for rotation in ROTATIONS[1:]:
            data = matrix_for(rotation)
            old = run(data, None)
            new = run(data, selected)
            safe = bool(
                new["checker"][0]
                and new["finite"]
                and new["fallbacks"] == old["fallbacks"]
            )
            rotations.append(
                {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
            )
            all_safe &= safe
            print(rotation, safe, flush=True)
            if not safe:
                break
    parent = None
    if all_safe:
        parent = paired(
            {
                "production": lambda: run_parent(actual, None),
                "candidate": lambda: run_parent(actual, selected),
            },
            pairs=24,
        )
        old = parent["samples_ms"]["production"]
        new = parent["samples_ms"]["candidate"]
        savings = [a - b for a, b in zip(old, new)]
        parent["paired_savings_ms"] = savings
        parent["paired_saving_median_ms"] = statistics.median(savings)
        parent["wins"] = sum(value > 0 for value in savings)
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 0.75 and parent["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E869 mixed512 pooled two-stage n320",
        "source_hash": source_hash(),
        "projected_shape": list(projected.shape),
        "stage": stage,
        "baseline": baseline,
        "screens": screens,
        "parent_micro": parent_micro,
        "selected": selected,
        "rotations": rotations,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def run_parent(data: torch.Tensor, label: str | None):
    with patched(label):
        return sub.custom_kernel(data)


if __name__ == "__main__":
    main()
