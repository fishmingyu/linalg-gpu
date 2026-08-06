"""E868: exact two-probe fused Lanczos3 for dense2048's n1024 children.

One CTA owns one (matrix, Walsh probe) recurrence and emits only its 3x3
tridiagonal coefficients.  The existing tiny batched EVD and weighted median
then reproduce the generic two-probe estimator.  This keeps the numerical
dependency found by E867 while deleting the large framework DAG.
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
OUTPUT = ROOT / "results/e868_dense2048_child_two_probe_lanczos_ca34738d.json"
ORIGINAL_SPLIT = sub.spectral_split_eigh_2048
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
NAME = "e868_n1024_lanczos3_probe_cta"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def kernel_source() -> str:
    source = (
        sub._E096_LANCZOS3_SOURCE.replace(sub._E096_LANCZOS3_NAME, NAME)
        .replace("constexpr int N = 352;", "constexpr int N = 1024;")
        .replace("0.05330017908890261f", "0.03125f")
        .replace(
            "float* __restrict__ median,\n"
            "    float* __restrict__ lower,\n"
            "    float* __restrict__ upper,",
            "float* __restrict__ diagonal_out,\n"
            "    float* __restrict__ off_out,",
        )
        .replace(
            "const int batch = blockIdx.x;\n  const int tid = threadIdx.x;",
            "const int batch = blockIdx.x;\n"
            "  const int probe = blockIdx.y;\n"
            "  const int tid = threadIdx.x;",
        )
        .replace(
            "current[row] = 0.03125f;",
            "current[row] = (probe && (row & 1)) ? -0.03125f : 0.03125f;",
        )
    )
    analytic = source.index(
        "  if (tid == 0) {\n    const float a = diagonal[0];"
    )
    source = source[:analytic] + (
        "  const int owner = batch * 2 + probe;\n"
        "  if (tid < 3) diagonal_out[owner * 3 + tid] = diagonal[tid];\n"
        "  if (tid < 2) off_out[owner * 2 + tid] = off[tid];\n"
        "}\n"
    )
    return source


@functools.cache
def two_probe_kernel():
    source = kernel_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def child_two_probe_stats(
    matrix: torch.Tensor, *, steps: int = 3, probes: int = 2
):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return sub.stochastic_lanczos_stats(
            matrix, steps=steps, probes=probes
        )
    batch = matrix.shape[0]
    diagonal = torch.empty((batch * 2, 3), device=matrix.device)
    off_diagonal = torch.empty((batch * 2, 2), device=matrix.device)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    two_probe_kernel().launch(
        (batch, 2, 1),
        (512, 1, 1),
        (matrix, diagonal, off_diagonal, dense_flags),
    )
    tridiagonal = (
        torch.diag_embed(diagonal)
        + torch.diag_embed(off_diagonal, offset=1)
        + torch.diag_embed(off_diagonal, offset=-1)
    )
    nodes, vectors = torch.linalg.eigh(tridiagonal)
    nodes = nodes.reshape(batch, 2, 3)
    weights = vectors[:, 0, :].square().reshape(batch, 2, 3)
    sorted_nodes, order = nodes.reshape(batch, 6).sort(dim=-1)
    sorted_weights = weights.reshape(batch, 6).gather(1, order) * 0.5
    median_index = (sorted_weights.cumsum(dim=-1) < 0.5).sum(dim=-1)
    median_index.clamp_max_(5)
    median = sorted_nodes.gather(1, median_index[:, None])[:, 0]
    return median, sorted_nodes[:, 0], sorted_nodes[:, -1]


def build_candidate_split():
    source = inspect.getsource(ORIGINAL_SPLIT).replace(
        "def spectral_split_eigh_2048(",
        "def e868_spectral_split_eigh_2048(",
        1,
    )
    anchor = "                orthogonalize_fn=orthogonalize_fn,\n"
    if source.count(anchor) != 1:
        raise RuntimeError("large split stats anchor changed")
    source = source.replace(
        anchor,
        anchor + "                lanczos_stats_fn=_E868_CHILD_STATS,\n",
        1,
    )
    namespace = dict(sub.__dict__)
    namespace["_E868_CHILD_STATS"] = child_two_probe_stats
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e868_spectral_split_eigh_2048"]


CANDIDATE_SPLIT = build_candidate_split()


@contextmanager
def patched(candidate: bool):
    sub.spectral_split_eigh_2048 = CANDIDATE_SPLIT if candidate else ORIGINAL_SPLIT
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPLIT


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def run(data: torch.Tensor, candidate: bool) -> dict:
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


def paired(data: torch.Tensor, pairs: int = 24) -> dict:
    def call(candidate):
        with patched(candidate):
            return sub.custom_kernel(data)

    old = lambda: call(False)
    new = lambda: call(True)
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


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = []
    actual = None
    all_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        if rotation is None:
            actual = data
        old = run(data, False)
        new = run(data, True)
        safe = bool(
            new["checker"][0]
            and new["finite"]
            and new["fallbacks"] == old["fallbacks"]
        )
        rows.append(
            {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
        )
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe:
            break
    parent = paired(actual) if all_safe else None
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 0.75 and parent["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E868 dense2048 child two-probe fused Lanczos3",
        "source_hash": source_hash(),
        "rows": rows,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
