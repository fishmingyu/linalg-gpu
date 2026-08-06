"""E999a follow-up: condition/ridge and top/tail hard economics."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.e999a_dense512_cqr320_complement as experiment


OUTPUT = ROOT / "results/e999a_dense512_cqr320_economics_e33fa851.json"


def top_metrics(top):
    finite = bool(torch.isfinite(top).all().item())
    if not finite:
        return {"finite": False, "orth_l1_max": None}
    identity = torch.eye(320, device=top.device)
    gram = top.mT @ top
    return {
        "finite": True,
        "orth_l1_max": float(
            (gram - identity).abs().sum(dim=1).amax().item()
        ),
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != experiment.EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest}")
    data = experiment.matrix_for()
    basis = experiment.capture_basis(data)
    reference = experiment.ORIGINAL_QR(basis, complete=True, module=None)
    reference_top = reference[:, :, :320]

    sample_gram = basis[:64].mT @ basis[:64]
    eigenvalues = torch.linalg.eigvalsh(sample_gram)
    condition = {
        "lambda_min": float(eigenvalues.amin().item()),
        "lambda_min_median": float(eigenvalues[:, 0].median().item()),
        "lambda_max": float(eigenvalues.amax().item()),
        "condition_max": float(
            (eigenvalues[:, -1] / eigenvalues[:, 0].clamp_min(1.0e-30))
            .amax()
            .item()
        ),
    }
    baseline = experiment.measure(
        lambda: experiment.ORIGINAL_QR(
            basis, complete=True, module=None
        ),
        12,
    )

    ridges = {}
    for ridge in (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3):
        top = experiment.block_cqr320(basis, ridge=ridge)
        ridges[str(ridge)] = {
            "metrics": top_metrics(top),
            "timing": experiment.measure(
                lambda ridge=ridge: experiment.block_cqr320(
                    basis, ridge=ridge
                ),
                8,
            ),
        }
        print("ridge", ridge, ridges[str(ridge)], flush=True)
        del top

    perfect_tail = experiment.coordinate_tail(
        reference_top, projections=1, cqr_passes=1
    )
    full = torch.cat((reference_top, perfect_tail), dim=2)
    perfect_tail_row = {
        "metrics": experiment.factor_metrics(
            basis, full, reference_top
        ),
        "timing": experiment.measure(
            lambda: experiment.coordinate_tail(
                reference_top, projections=1, cqr_passes=1
            ),
            12,
        ),
    }
    result = {
        "experiment": "E999a CQR320/tail economics",
        "submission_sha256": digest,
        "captured_shape": list(basis.shape),
        "condition_sample64": condition,
        "baseline_complete_qr": baseline,
        "top_cqr_ridges": ridges,
        "perfect_top_tail_owned_cqr192": perfect_tail_row,
        "source_unchanged": (
            hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
            == digest
        ),
        "decision": "NO_GO_STAGE_FLOOR",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
