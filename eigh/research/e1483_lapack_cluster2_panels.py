"""E1483: split LAPACK 96-column Householder panels across a cluster2.

The production compact active-QR panels use one 384-thread CTA and keep all
96 reflector columns in roughly 197 KiB of shared memory.  Reuse the proven
n1024 cluster2 panel template at the compact LAPACK pitches: rank0 owns the
first 48 columns and publishes them through DSM, while rank1 owns the second
48.  This changes dependency ownership but preserves column order and scalar
Householder arithmetic.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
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
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1483_lapack_cluster2_panels.json"
ORIGINAL_ROOT_PANELS = sub._lapack_active256_panel_kernels
ORIGINAL_CHILD_PANELS = sub._lapack_child_active128_panel_kernels
ORIGINAL_ROOT = sub._lapack_active256_complete
ORIGINAL_CHILD = sub._lapack_child_active128_complete


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


class ClusterPanel:
    def __init__(self, kernel, rows):
        self.kernel = kernel
        self.rows = rows

    def launch(self, grid, block, args, **kwargs):
        batch = int(grid[0])
        kwargs["shared_mem"] = (self.rows * 48 + 96) * 4 + 96 * 8
        return self.kernel.launch((batch * 2, 1, 1), (384, 1, 1), args, **kwargs)


def retarget_source(*, total_rows: int, active: int, rows: tuple[int, ...], tag: str):
    source = sub._N1024_GAU_PANEL_SOURCE
    names = []
    for index, panel_rows in enumerate(rows):
        old_name = f"qr2_gau_n1024_p{index}"
        new_name = f"e1483_{tag}_p{index}_cluster2"
        old_body = f"qr2_gau_panel_body<{1024 - index * 96}, 96, 1024, 4>"
        new_body = f"qr2_gau_panel_body<{panel_rows}, 96, {active}, 4>"
        if source.count(old_name) != 1 or source.count(old_body) != 1:
            raise RuntimeError(f"cluster panel anchor {index} changed")
        source = source.replace(old_name, new_name, 1)
        source = source.replace(old_body, new_body, 1)
        names.append(new_name)
    source = (
        source.replace(
            "input += batch * N * N;",
            f"input += batch * {total_rows} * {active};",
        )
        .replace(
            "output += batch * N * N;",
            f"output += batch * {total_rows} * {active};",
        )
        .replace("tau += batch * N;", f"tau += batch * {active};")
    )
    return source, tuple(names)


@lru_cache(maxsize=1)
def cluster_panels():
    root_source, root_names = retarget_source(
        total_rows=512, active=256, rows=(512, 416), tag="root"
    )
    root_image = sub._fast_nvrtc_compile(root_source, root_names[0])
    root = tuple(
        ClusterPanel(sub.CUDAKernel(root_image, name), rows)
        for name, rows in zip(root_names, (512, 416))
    )
    root = (*root, ORIGINAL_ROOT_PANELS()[2])

    child_source, child_names = retarget_source(
        total_rows=256, active=128, rows=(256,), tag="child"
    )
    child_image = sub._fast_nvrtc_compile(child_source, child_names[0])
    child = (
        ClusterPanel(sub.CUDAKernel(child_image, child_names[0]), 256),
        ORIGINAL_CHILD_PANELS()[1],
    )
    return root, child


@contextmanager
def patched(mode: str | None):
    if mode is not None:
        root, child = cluster_panels()
        production_root = ORIGINAL_ROOT_PANELS()
        production_child = ORIGINAL_CHILD_PANELS()
        if mode == "root_p0":
            sub._lapack_active256_panel_kernels = lambda: (
                root[0], production_root[1], production_root[2]
            )
        elif mode == "root_p1":
            sub._lapack_active256_panel_kernels = lambda: (
                production_root[0], root[1], production_root[2]
            )
        elif mode == "root_both":
            sub._lapack_active256_panel_kernels = lambda: root
        elif mode == "child_p0":
            sub._lapack_child_active128_panel_kernels = lambda: child
        elif mode == "all":
            sub._lapack_active256_panel_kernels = lambda: root
            sub._lapack_child_active128_panel_kernels = lambda: child
        else:
            raise ValueError(mode)
    try:
        yield
    finally:
        sub._lapack_active256_panel_kernels = ORIGINAL_ROOT_PANELS
        sub._lapack_child_active128_panel_kernels = ORIGINAL_CHILD_PANELS


@torch.no_grad()
def root(matrix, mode):
    with patched(mode):
        return ORIGINAL_ROOT(matrix)


@torch.no_grad()
def child(matrix, mode):
    with patched(mode):
        return ORIGINAL_CHILD(matrix)


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs=20):
    for function in (base, candidate, candidate, base):
        output = function()
        del output
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cluster_panels()
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {"root": [], "child": []}

    def root_capture(matrix):
        captured["root"].append(matrix.detach().clone())
        return ORIGINAL_ROOT(matrix)

    def child_capture(matrix):
        if not captured["child"]:
            captured["child"].append(matrix.detach().clone())
        return ORIGINAL_CHILD(matrix)

    sub._lapack_active256_complete = root_capture
    sub._lapack_child_active128_complete = child_capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._lapack_active256_complete = ORIGINAL_ROOT
        sub._lapack_child_active128_complete = ORIGINAL_CHILD
    root_input = captured["root"][0]
    child_input = captured["child"][0]

    stage = {}
    for mode in ("root_p0", "root_p1", "root_both"):
        stage[mode] = paired(
            lambda: root(root_input, None),
            lambda m=mode: root(root_input, m),
            16,
        )
        print(mode, json.dumps(stage[mode]), flush=True)
    stage["child_p0"] = paired(
        lambda: child(child_input, None),
        lambda: child(child_input, "child_p0"),
        16,
    )
    print("child_p0", json.dumps(stage["child_p0"]), flush=True)

    winners = [
        mode
        for mode in ("root_p0", "root_p1", "root_both", "child_p0")
        if stage[mode]["paired_saving_median_ms"] >= 0.05
    ]
    if "root_both" in winners and "child_p0" in winners:
        selected = "all"
    elif "root_both" in winners:
        selected = "root_both"
    elif "child_p0" in winners:
        selected = "child_p0"
    elif winners:
        selected = max(
            winners, key=lambda mode: stage[mode]["paired_saving_median_ms"]
        )
    else:
        selected = None

    if selected is not None:
        trial = parent(data, selected)
        checker = list(check_implementation(data, trial))
        difference = {
            "q_max_abs": float((baseline[0] - trial[0]).abs().amax()),
            "l_max_abs": float((baseline[1] - trial[1]).abs().amax()),
        }
        parent_timing = (
            paired(
                lambda: parent(data, None),
                lambda: parent(data, selected),
                24,
            )
            if checker[0]
            else None
        )
    else:
        checker = difference = parent_timing = None

    result = {
        "experiment": "E1483 LAPACK cluster2 Householder panels",
        "submission_sha256": EXPECTED,
        "stage": stage,
        "selected": selected,
        "checker": checker,
        "difference": difference,
        "parent": parent_timing,
        "decision": (
            "CONTINUE_ROTATIONS"
            if parent_timing
            and parent_timing["paired_saving_median_ms"] >= 0.10
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
