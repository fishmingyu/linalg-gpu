"""Full-1280-leaf confirmation of E995b's best b40 IEEE schedule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation
import research.e995b_dense512_n160_block_jacobi_math as experiment


OUTPUT = ROOT / "results/e995b_dense512_n160_block_jacobi_full_e33fa851.json"


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != experiment.EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest}")
    data = experiment.dense512_actual()
    leaves = experiment.capture_leaves(data)
    matrix = leaves.clone()
    vectors = torch.eye(160, device=leaves.device).expand(1280, -1, -1).clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    sweeps = []
    try:
        for sweep in range(1, 5):
            matrix, vectors, times = experiment.one_sweep(
                matrix, vectors, 40
            )
            off = matrix - torch.diag_embed(
                matrix.diagonal(dim1=-2, dim2=-1)
            )
            relative = (
                off.abs().sum(dim=1).amax(dim=1)
                / leaves.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
            )
            row = {
                "sweep": sweep,
                "relative_off_max": float(relative.amax().item()),
                "relative_off_median": float(relative.median().item()),
                "framework_round_sum_ms": sum(times),
                "framework_round_times_ms": times,
            }
            sweeps.append(row)
            print(row, flush=True)
        output = experiment.factors(leaves, vectors)
        checker = list(check_implementation(leaves, output))
    finally:
        torch.set_float32_matmul_precision(previous)
    result = {
        "experiment": "E995b full1280 b40 IEEE four-sweep confirmation",
        "submission_sha256": digest,
        "shape": list(leaves.shape),
        "sweeps": sweeps,
        "checker": checker,
        "source_unchanged": (
            hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
            == digest
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
