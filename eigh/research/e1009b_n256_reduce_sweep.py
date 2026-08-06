"""E1009b: sweep n256 Householder panel B and CTA size.

Only the reduction kernel changes.  The production solve, adjacent repair,
reflector replay, and optional leaf Newton are used unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "c47c85b82e31ea63d444f06d70046504d70320dd0d09fa1137912f7f65f59706"
OUTPUT = ROOT / "results/e1009b_n256_reduce_sweep_c47c85b8.json"
N = 256
VARIANTS = tuple(
    (panel, threads)
    for panel in (2, 3, 4)
    for threads in (512, 768, 1024)
)
ORIGINAL_KERNEL_FN = sub._e208_reduce256_kernel
ORIGINAL_SHARED = sub._E208_REDUCE256_SHARED_BYTES
ORIGINAL_MIXED_LEAF = sub._e208_dense1024_leaf_eigh
ORIGINAL_PURE_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def shared_bytes(panel: int) -> int:
    return (
        N * (N + 1) // 2 + 2 * panel * N + N + 32 + 2 * panel
    ) * 4


def source_for(panel: int, threads: int):
    if threads not in (512, 768, 1024):
        raise ValueError(threads)
    warps = threads // 32
    group = 4 if threads == 1024 else 2
    rows = threads // 16
    name = f"e1009b_reduce256_b{panel}_t{threads}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    anchors = {
        "shape": "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        "launch": "__launch_bounds__(768,1)",
        "name": sub._E185_N176_BLOCK4_REDUCE_NAME,
        "total0": "float total=tid<24?scratch[tid]:0.f;",
        "total1": "total=tid<24?scratch[tid]:0.f;",
        "group": "constexpr int G=4;",
        "update": "constexpr int PAIRS=16,ROWS=48;",
    }
    expected_counts = {"total1": 2}
    for label, anchor in anchors.items():
        if source.count(anchor) != expected_counts.get(label, 1):
            raise RuntimeError(f"template anchor {label} changed")
    source = source.replace(
        anchors["shape"],
        f"constexpr int N=256,TRI=N*(N+1)/2,B={panel};",
    )
    source = source.replace(
        anchors["launch"], f"__launch_bounds__({threads},1)"
    )
    source = source.replace(anchors["name"], name)
    source = source.replace(
        anchors["total0"],
        f"float total=tid<{warps}?scratch[tid]:0.f;",
    )
    source = source.replace(
        anchors["total1"],
        f"total=tid<{warps}?scratch[tid]:0.f;",
    )
    source = source.replace(anchors["group"], f"constexpr int G={group};")
    source = source.replace(
        anchors["update"], f"constexpr int PAIRS=16,ROWS={rows};"
    )
    return name, source


@lru_cache(maxsize=None)
def kernel(panel: int, threads: int):
    name, source = source_for(panel, threads)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(panel: int, threads: int):
    candidate = kernel(panel, threads)
    sub._e208_reduce256_kernel = lambda: candidate
    sub._E208_REDUCE256_SHARED_BYTES = shared_bytes(panel)
    try:
        yield
    finally:
        sub._e208_reduce256_kernel = ORIGINAL_KERNEL_FN
        sub._E208_REDUCE256_SHARED_BYTES = ORIGINAL_SHARED


@torch.no_grad()
def capture_leaves():
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    dense1024 = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    captures = {"mixed": [], "dense1024": []}

    def mixed_leaf(leaves, *args, **kwargs):
        captures["mixed"].append(leaves.detach().clone())
        return ORIGINAL_MIXED_LEAF(leaves, *args, **kwargs)

    def pure_leaf(leaves, *args, **kwargs):
        captures["dense1024"].append(leaves.detach().clone())
        return ORIGINAL_PURE_LEAF(leaves, *args, **kwargs)

    sub._e208_dense1024_leaf_eigh = mixed_leaf
    try:
        mixed_output = sub.custom_kernel(mixed)
        torch.cuda.synchronize()
    finally:
        sub._e208_dense1024_leaf_eigh = ORIGINAL_MIXED_LEAF
    sub._e507_dense1024_leaf_eigh_skip_newton = pure_leaf
    try:
        dense_output = sub.custom_kernel(dense1024)
        torch.cuda.synchronize()
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_PURE_LEAF
    if len(captures["mixed"]) != 1 or len(captures["dense1024"]) != 1:
        raise RuntimeError(
            f"unexpected leaf calls: mixed={len(captures['mixed'])}, "
            f"dense={len(captures['dense1024'])}"
        )
    parent_checks = {
        "mixed": list(check_implementation(mixed, mixed_output)),
        "dense1024": list(check_implementation(dense1024, dense_output)),
    }
    return captures, parent_checks


@torch.no_grad()
def reduction(leaves, panel, threads):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, N), device=leaves.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    kernel(panel, threads).launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (leaves, saved, diagonal, off, timers),
        shared_mem=shared_bytes(panel),
    )
    return saved, diagonal, off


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


def measure(function, repeats=24):
    for _ in range(4):
        output = function()
        del output
    samples = [elapsed(function) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def leaf_check(leaves, panel, threads, pure):
    saved, diagonal, off = reduction(leaves, panel, threads)
    batch = leaves.shape[0]
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    solve = (
        sub._e743_dense1024_solve256_kernel()
        if pure else sub._e208_solve256_kernel()
    )
    solve.launch(
        (batch, 1, 1),
        (256, 1, 1),
        (diagonal, off, vectors, values, workspace),
    )
    vectors = sub.repair_twisted256_adjacent(
        vectors, values, gap_threshold=1.0e-4
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if not pure:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    checker = list(check_implementation(leaves, (vectors, values)))
    return {
        "checker": checker,
        "finite": bool(
            torch.isfinite(vectors).all().item()
            and torch.isfinite(values).all().item()
        ),
    }


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    captures, parent_checks = capture_leaves()
    mixed_leaves = captures["mixed"][0]
    pure_leaves = captures["dense1024"][0]
    rows = []
    for panel, threads in VARIANTS:
        print("variant", panel, threads, flush=True)
        mixed_timing = measure(
            lambda panel=panel, threads=threads: reduction(
                mixed_leaves, panel, threads
            )
        )
        pure_timing = measure(
            lambda panel=panel, threads=threads: reduction(
                pure_leaves, panel, threads
            )
        )
        row = {
            "panel": panel,
            "threads": threads,
            "matvec_group": 4 if threads == 1024 else 2,
            "shared_bytes": shared_bytes(panel),
            "mixed_batch146_timing": mixed_timing,
            "pure_dense1024_batch240_timing": pure_timing,
            "mixed_leaf_check": leaf_check(
                mixed_leaves, panel, threads, False
            ),
            "pure_leaf_check": leaf_check(
                pure_leaves, panel, threads, True
            ),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    production = next(
        row for row in rows if row["panel"] == 4 and row["threads"] == 1024
    )
    for row in rows:
        row["mixed_saving_vs_b4t1024_ms"] = (
            production["mixed_batch146_timing"]["median_ms"]
            - row["mixed_batch146_timing"]["median_ms"]
        )
        row["pure_saving_vs_b4t1024_ms"] = (
            production["pure_dense1024_batch240_timing"]["median_ms"]
            - row["pure_dense1024_batch240_timing"]["median_ms"]
        )
    eligible = [
        row for row in rows
        if row["mixed_leaf_check"]["checker"][0]
        and row["pure_leaf_check"]["checker"][0]
        and row["mixed_saving_vs_b4t1024_ms"] >= 0.15
    ]
    selected = max(
        eligible,
        key=lambda row: row["mixed_saving_vs_b4t1024_ms"],
        default=None,
    )
    result = {
        "experiment": "E1009b n256 reduction panel/thread sweep",
        "submission_sha256": observed,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "captured_shapes": {
            "mixed_spectrum_rowscale_pooled": list(mixed_leaves.shape),
            "pure_dense1024": list(pure_leaves.shape),
        },
        "capture_parent_checks": parent_checks,
        "invariants": {
            "solve_unchanged": True,
            "adjacent_repair_unchanged": True,
            "reflector_replay_unchanged": True,
            "pure_leaf_newton_policy_unchanged": True,
        },
        "rows": rows,
        "stage_gate_ms": 0.15,
        "selected": (
            None if selected is None else {
                "panel": selected["panel"],
                "threads": selected["threads"],
                "mixed_saving_ms": selected[
                    "mixed_saving_vs_b4t1024_ms"
                ],
                "pure_saving_ms": selected[
                    "pure_saving_vs_b4t1024_ms"
                ],
            }
        ),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("selected", json.dumps(result["selected"]), flush=True)


if __name__ == "__main__":
    main()
