"""Formal E083 audit: replace checkpoint-0 CQR by column normalization."""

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
        checkpoint_mode="normalize_first",
        complement_mode="householder",
    )


audit.candidate = candidate
audit.RESULT_PATH = (
    ROOT
    / "results/bw493_dense512_normalize_first_audit.json"
)
audit.EXPERIMENT = "BW493_dense512_normalize_first_audit"
audit.CANDIDATE_DESCRIPTION = (
    "keep three P^4 applications; replace checkpoint-0 CQR by column-wise "
    "normalization; retain checkpoint-1 half2 CQR and checkpoint-2 FP32 CQR"
)


if __name__ == "__main__":
    audit.main()
