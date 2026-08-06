"""E867: fixed-shape fused Lanczos3 for dense2048 root and n1024 children.

The large recursive solver still calls the generic two-probe Python Lanczos
at both levels.  Its three matvecs, reductions, pointwise updates and tiny EVD
account for about 3.9 ms of parent deletion value.  Reuse the validated n1024
one-CTA kernel and instantiate its identical recurrence for n2048.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import inspect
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
OUTPUT = ROOT / "results/e867_dense2048_fused_lanczos3_ca34738d.json"
ORIGINAL_SPLIT = sub.spectral_split_eigh_2048
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
NAME = "e867_n2048_fused_lanczos3"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def n2048_kernel():
    source = (
        sub._E096_LANCZOS3_SOURCE.replace(sub._E096_LANCZOS3_NAME, NAME)
        .replace("constexpr int N = 352;", "constexpr int N = 2048;")
        .replace("0.05330017908890261f", "0.02209708691207961f")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def fused_n2048(matrix: torch.Tensor):
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    n2048_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (matrix, median, lower, upper, dense_flags),
    )
    return median, lower, upper


@torch.no_grad()
def root_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if steps == 3 and matrix.shape[-1] == 2048:
        return fused_n2048(matrix)
    return sub.stochastic_lanczos_stats(matrix, steps=steps, probes=probes)


@torch.no_grad()
def child_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if steps == 3 and matrix.shape[-1] == 1024:
        return sub._e189_fused_n1024_lanczos3(matrix, steps=3, probes=1)
    return sub.stochastic_lanczos_stats(matrix, steps=steps, probes=probes)


@torch.no_grad()
def both_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] == 2048:
        return root_stats(matrix, steps=steps, probes=probes)
    return child_stats(matrix, steps=steps, probes=probes)


def build_candidate_split(label: str, stats):
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def spectral_split_eigh_2048(",
        f"def e867_spectral_split_eigh_2048_{label}(",
        1,
    )
    anchor = "                orthogonalize_fn=orthogonalize_fn,\n"
    if source.count(anchor) != 1:
        raise RuntimeError("large split stats anchor changed")
    source = source.replace(
        anchor,
        anchor + "                lanczos_stats_fn=_E867_LARGE_STATS,\n",
        1,
    )
    namespace = dict(sub.__dict__)
    namespace["_E867_LARGE_STATS"] = stats
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e867_spectral_split_eigh_2048_{label}"]


CANDIDATE_SPLITS = {
    "root": build_candidate_split("root", root_stats),
    "child": build_candidate_split("child", child_stats),
    "both": build_candidate_split("both", both_stats),
}


@contextmanager
def patched(candidate: str | None):
    sub.spectral_split_eigh_2048 = (
        ORIGINAL_SPLIT if candidate is None else CANDIDATE_SPLITS[candidate]
    )
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPLIT


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def run(data: torch.Tensor, candidate: str | None) -> dict:
    original = torch.linalg.eigh
    calls = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 2048:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        with patched(candidate):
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


def paired(data: torch.Tensor, candidate_label: str, pairs: int = 24) -> dict:
    def call(candidate):
        with patched(candidate):
            return sub.custom_kernel(data)

    old = lambda: call(None)
    new = lambda: call(candidate_label)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def safe_pair(old: dict, new: dict) -> bool:
    return bool(
        new["checker"][0]
        and new["finite"]
        and new["fallbacks"] == old["fallbacks"]
    )


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    baseline = run(actual, None)
    screens = {}
    for label in CANDIDATE_SPLITS:
        candidate = run(actual, label)
        screens[label] = {
            "safe": safe_pair(baseline, candidate),
            "candidate": candidate,
        }
        print(label, screens[label], flush=True)
    survivors = [label for label, row in screens.items() if row["safe"]]
    micro = {label: paired(actual, label, pairs=8) for label in survivors}
    selected = None
    if survivors:
        selected = max(
            survivors,
            key=lambda label: micro[label]["paired_saving_median_ms"],
        )
    rows = []
    all_safe = selected is not None
    if selected is not None:
        for rotation in ROTATIONS[1:]:
            data = matrix_for(rotation)
            old = run(data, None)
            new = run(data, selected)
            safe = safe_pair(old, new)
            rows.append(
                {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
            )
            all_safe &= safe
            print(rotation, safe, old, new, flush=True)
            if not safe:
                break
    parent = paired(actual, selected) if all_safe else None
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 1.0 and parent["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E867 dense2048 fused Lanczos3",
        "source_hash": source_hash(),
        "baseline": baseline,
        "screens": screens,
        "micro_parent": micro,
        "selected": selected,
        "rows": rows,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
