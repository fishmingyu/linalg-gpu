"""E830: exact31 sensitivity to one cluster4 Gram/T32 panel."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e829_mixed1024_hybrid_cluster_gram as hybrid
from research import e822_standalone_cluster_gram_t32 as standalone


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e830_mixed1024_cluster_single_panel.json"


@torch.no_grad()
def main():
    if hybrid.source_hash() != hybrid.EXPECTED_HASH:
        raise RuntimeError(hybrid.source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    standalone.kernels()
    exact = hybrid.exact_input(hybrid.matrix_for())
    baseline = list(check_implementation(exact, hybrid.ORIGINAL_EXACT(exact)))
    rows = []
    for panel_id in range(hybrid.PANELS):
        checker = list(check_implementation(exact, hybrid.candidate_exact(exact, "single", panel_id)))
        row = {"panel_id": panel_id, "active_rows": 1024 - (panel_id + 1) * 32, "checker": checker}
        rows.append(row); print(row, flush=True)
    result = {"experiment": "E830 single-panel cluster4 sensitivity",
              "submission_sha256": hybrid.EXPECTED_HASH, "baseline": baseline,
              "panels": rows, "passing_panel_ids": [row["panel_id"] for row in rows if row["checker"][0]],
              "submission_sha256_at_finish": hybrid.source_hash(), "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
