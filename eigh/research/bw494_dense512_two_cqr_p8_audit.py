"""Formal E083 audit: two CQR checkpoints with balanced P^8 filtering."""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.bw492_dense512_skip_first_cqr_audit as audit
from research.bw491_dense512_checkpoint_complement_screen import candidate_split


@torch.no_grad()
def candidate(projected: torch.Tensor):
    return candidate_split(
        projected,
        checkpoint_mode="skip_middle",
        complement_mode="householder",
        operator_mode="p4_p2_p2",
    )


audit.candidate = candidate
audit.EXPECTED_HASH = (
    "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
)
audit.RESULT_PATH = ROOT / "results/bw494_dense512_two_cqr_p8_audit.json"
audit.EXPERIMENT = "BW494_dense512_two_cqr_p8_audit"
audit.CANDIDATE_DESCRIPTION = (
    "balanced one-sided low range: P^4 -> checkpoint-0 CQR, then P^2 and "
    "P^2 without a middle CQR, followed by checkpoint-2 FP32 CQR; total P^8"
)


if __name__ == "__main__":
    audit.main()
