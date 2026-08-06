"""E831: inject cluster4 Gram into the *actual* production exact1024 path.

E829/E830 reimplemented dense_to_band32 and exposed a final-panel lifetime
bug even when no cluster panel was selected.  This audit instead wraps only
the production Gram kernel factory; all allocation, QR, update, replay, and
backtransform code remains byte-for-byte production code.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e829_mixed1024_hybrid_cluster_gram as helper
from research import e822_standalone_cluster_gram_t32 as standalone


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e831_mixed1024_cluster_gram_inplace_audit.json"
ORIGINAL_FACTORY = sub._e197_fused_gram_t32_kernel
ORIGINAL_KERNEL = ORIGINAL_FACTORY()
ORIGINAL_EXACT = sub._e549_owned_exact1024


class HybridKernel:
    def __init__(self, selected, cluster_size=4):
        self.selected = frozenset(selected)
        self.cluster_size = cluster_size

    def launch(self, grid, block, shared_mem, args):
        panel_rows = int(args[3])
        n = int(args[4])
        panel_id = (n - panel_rows) // 32 - 1
        if panel_id in self.selected:
            batch = int(args[0].shape[0])
            return standalone.kernels()[self.cluster_size].launch(
                grid=(batch * self.cluster_size, 1, 1), block=(512, 1, 1),
                shared_mem=standalone.SHARED_BYTES, args=args)
        return ORIGINAL_KERNEL.launch(
            grid=grid, block=block, args=args, shared_mem=shared_mem)


@contextlib.contextmanager
def patched(selected, cluster_size=4):
    wrapper = HybridKernel(selected, cluster_size)
    sub._e197_fused_gram_t32_kernel = lambda: wrapper
    try:
        yield
    finally:
        sub._e197_fused_gram_t32_kernel = ORIGINAL_FACTORY


@torch.no_grad()
def exact_call(exact, selected):
    with patched(selected):
        return ORIGINAL_EXACT(exact)


@torch.no_grad()
def main():
    if helper.source_hash() != helper.EXPECTED_HASH:
        raise RuntimeError(helper.source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    standalone.kernels()
    exact = helper.exact_input(helper.matrix_for())
    baseline = list(check_implementation(exact, exact_call(exact, set())))
    all_cluster = list(check_implementation(exact, exact_call(exact, set(range(31)))))
    rows = []
    for panel_id in range(31):
        checker = list(check_implementation(exact, exact_call(exact, {panel_id})))
        row = {"panel_id": panel_id, "active_rows": 1024 - (panel_id + 1) * 32, "checker": checker}
        rows.append(row); print(row, flush=True)
    result = {"experiment": "E831 production-path cluster4 Gram injection audit",
              "submission_sha256": helper.EXPECTED_HASH, "baseline": baseline,
              "all_cluster": all_cluster, "panels": rows,
              "passing_panel_ids": [row["panel_id"] for row in rows if row["checker"][0]],
              "submission_sha256_at_finish": helper.source_hash(), "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
