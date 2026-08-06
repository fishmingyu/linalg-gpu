"""E1257: cluster5/6/7/8 ownership sweep for bitwise panel Gram/T32."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1255_inplace_active_dense_to_band as inplace
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8e47ad00bc49087fd3d0a2ffda4b46fe6dd62b453dfedf976b235a1499f6f165"
OUTPUT = ROOT / "results/e1257_cluster_gram_topology_sweep.json"
ORIGINAL = sub._e834_entry_sharded_gram_t32_kernel


class Launcher:
    def __init__(self, cluster):
        self.cluster = cluster
        old_name = sub._E834_ENTRY_SHARDED_GRAM_T32_NAME
        name = f"e1257_entry_sharded_gram_t32_cluster{cluster}"
        per = (32 * 31 // 2 + cluster - 1) // cluster
        source = sub._E834_ENTRY_SHARDED_GRAM_T32_SOURCE
        source = source.replace(old_name, name, 1)
        source = source.replace(
            "__cluster_dims__(4, 1, 1)",
            f"__cluster_dims__({cluster}, 1, 1)",
            1,
        )
        source = source.replace(
            "constexpr int CLUSTER = 4;",
            f"constexpr int CLUSTER = {cluster};",
            1,
        )
        source = source.replace(
            "constexpr int ENTRIES_PER_CTA = 128;",
            f"constexpr int ENTRIES_PER_CTA = {per};",
            1,
        )
        self.kernel = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)

    def launch(self, grid, block, args, shared_mem=0):
        batch = args[0].shape[0]
        self.kernel.launch(
            (batch * self.cluster, 1, 1), block, args, shared_mem=shared_mem
        )


@contextmanager
def patched(launcher):
    sub._e834_entry_sharded_gram_t32_kernel = (
        ORIGINAL if launcher is None else lambda: launcher
    )
    try:
        yield
    finally:
        sub._e834_entry_sharded_gram_t32_kernel = ORIGINAL


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=20):
    base(); candidate(); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, base), (True, candidate))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
        old.append(local[False]); new.append(local[True])
        savings.append(local[False] - local[True])
    return {
        "base_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    captured = []
    old_exact = sub._e549_owned_exact1024

    def capture(matrix):
        captured.append(matrix)
        return old_exact(matrix)

    sub._e549_owned_exact1024 = capture
    try:
        sub.custom_kernel(data); torch.cuda.synchronize()
    finally:
        sub._e549_owned_exact1024 = old_exact
    exact = captured[0]
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()

    launchers = {cluster: Launcher(cluster) for cluster in (5, 6, 7, 8)}

    def stage(launcher):
        with inplace.patched(True), patched(launcher):
            return sub.dense_to_band32(
                dense, precision="tf32", save_panels=True,
                symmetric_update=True, cluster_gram=True,
            )

    reference, _ = stage(None)
    rows = []
    for cluster, launcher in launchers.items():
        candidate, _ = stage(launcher)
        difference = (reference - candidate).abs()
        timing = paired(lambda: stage(None), lambda l=launcher: stage(l))
        row = {
            "cluster": cluster,
            "bitwise": bool(torch.equal(reference, candidate)),
            "max_abs": float(difference.amax()),
            "timing": timing,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    valid = [row for row in rows if row["bitwise"]]
    best = max(valid, key=lambda row: row["timing"]["paired_saving_median_ms"])
    selected = launchers[best["cluster"]]

    def parent(launcher):
        with inplace.patched(True), patched(launcher):
            return sub.custom_kernel(data)

    output = parent(selected)
    checker = list(check_implementation(data, output))
    parent_timing = paired(lambda: parent(None), lambda: parent(selected), 24)
    result = {
        "experiment": "E1257 cluster Gram topology sweep",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "best": best,
        "checker": checker,
        "parent_timing": parent_timing,
        "decision": "PROMOTE_TO_ROTATIONS" if checker[0] and best["timing"]["paired_saving_median_ms"] > 0 else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"best": best, "checker": checker,
                      "parent_timing": parent_timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
