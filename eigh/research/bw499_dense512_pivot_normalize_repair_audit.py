"""Formal audit of pivot-triggered normalize + checkpoint-1 repair."""

from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.bw497_dense512_pivot_guard_audit as audit
import research.bw491_dense512_checkpoint_complement_screen as screen


@torch.no_grad()
def guarded(projected: torch.Tensor):
    before = len(screen.PIVOT_GUARD_COUNTS)
    output = screen.candidate_split(
        projected,
        checkpoint_mode="pivot_guard_normalize",
        complement_mode="householder",
    )
    audit.RISK_LOG.append(screen.PIVOT_GUARD_COUNTS[before])
    return output


audit.guarded = guarded
audit.RESULT_PATH = (
    ROOT / "results/bw499_dense512_pivot_normalize_repair_audit.json"
)
audit.EXPERIMENT = "BW499_dense512_pivot_normalize_repair_audit"


if __name__ == "__main__":
    audit.main()
