"""E1390: localize orthogonality failures from E1389's 22-step n320 solve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1389_n320_rayleigh_bisection as candidate


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = candidate.EXPECTED
OUTPUT = ROOT / "results/e1390_n320_s22_failure_diagnostic.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def analyze(rotation):
    data = candidate.matrix(rotation)
    leaves = candidate.capture_leaf(data)
    baseline_q, baseline_l = sub.owned_eigh_n320(leaves)
    with candidate.policy(22):
        trial_q, trial_l = sub.owned_eigh_n320(leaves)

    eye = torch.eye(320, device=leaves.device)
    baseline_error = (baseline_q.mT @ baseline_q - eye).abs()
    trial_error = (trial_q.mT @ trial_q - eye).abs()
    row_l1 = trial_error.sum(dim=2)
    leaf_score, column = row_l1.max(dim=1)
    worst = torch.topk(leaf_score, 12)
    rows = []
    for score, leaf_index in zip(worst.values.cpu(), worst.indices.cpu()):
        index = int(leaf_index)
        col = int(column[index])
        values = trial_l[index]
        left_gap = float(values[col] - values[col - 1]) if col else None
        right_gap = float(values[col + 1] - values[col]) if col + 1 < 320 else None
        residual = leaves[index] @ trial_q[index] - trial_q[index] * values[None, :]
        residual_by_column = residual.square().sum(dim=0).sqrt()
        scale = float(values.abs().max())
        rows.append({
            "leaf": index,
            "column": col,
            "row_l1": float(score),
            "max_abs": float(trial_error[index].amax()),
            "baseline_row_l1_same_column": float(baseline_error[index, col].sum()),
            "left_gap": left_gap,
            "right_gap": right_gap,
            "column_residual": float(residual_by_column[col]),
            "maximum_column_residual": float(residual_by_column.max()),
            "value": float(values[col]),
            "spectral_scale": scale,
            "value_to_scale": abs(float(values[col])) / max(scale, 1.0e-30),
        })
    return {
        "rotation": rotation,
        "leaf_count": leaves.shape[0],
        "trial_max_row_l1": float(row_l1.max()),
        "baseline_max_row_l1": float(baseline_error.sum(dim=2).max()),
        "value_max_abs_difference": float((trial_l - baseline_l).abs().max()),
        "worst": rows,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rows = []
    for rotation in (3, 99173):
        row = analyze(rotation)
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1390 n320 s22 failure localization",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
