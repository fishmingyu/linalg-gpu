"""Diagnose E837 rotation-5907 reflector workspace disagreement."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from research import e837_e838_chain_cpasync_double_buffer as experiment


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e837_chain_reflector_race_diagnostic.json"


def active_mask(device):
    mask = torch.zeros((1024, 32, 64), device=device, dtype=torch.bool)
    for column in range(1022):
        count = (1024 - column - 2 + 31) // 32
        mask[column, :count, :32] = True
    return mask


@torch.no_grad()
def launch(matrix, selected_kernel, sentinel=None):
    output = matrix.clone()
    shape = (matrix.shape[0], 1024, 32, 64)
    if sentinel is None:
        reflectors = torch.empty(shape, device=matrix.device, dtype=torch.float32)
    else:
        reflectors = torch.full(
            shape, sentinel, device=matrix.device, dtype=torch.float32
        )
    selected_kernel.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    torch.cuda.synchronize()
    return output, reflectors


def comparison(left, right, mask):
    difference = left[1] != right[1]
    active = mask.unsqueeze(0).expand_as(difference)
    return {
        "tri_equal": bool(torch.equal(left[0], right[0])),
        "ref_full_equal": bool(torch.equal(left[1], right[1])),
        "ref_active_equal": bool(torch.equal(left[1][active], right[1][active])),
        "different_full": int(difference.sum()),
        "different_active": int((difference & active).sum()),
        "different_inactive": int((difference & ~active).sum()),
        "max_abs_active": float((left[1][active] - right[1][active]).abs().amax()),
    }


@torch.no_grad()
def main() -> None:
    environment = experiment.environment()
    matrix = experiment.matrix_for(5907)
    band = experiment.common_band(matrix)
    mask = active_mask(band.device)
    base_a = launch(band, experiment.base_kernel())
    base_b = launch(band, experiment.base_kernel())
    candidate_a = launch(band, experiment.kernel())
    candidate_b = launch(band, experiment.kernel())
    sentinel = 12345.25
    base_sentinel = launch(band, experiment.base_kernel(), sentinel)
    candidate_sentinel = launch(band, experiment.kernel(), sentinel)
    result = {
        "experiment": "E837 chain reflector race diagnostic rotation5907",
        "archive_submission_sha256": experiment.LINEAGE_HASH,
        "active_submission_sha256_ignored": experiment.source_hash(),
        "device": environment,
        "comparisons": {
            "base_repeat_empty": comparison(base_a, base_b, mask),
            "candidate_repeat_empty": comparison(candidate_a, candidate_b, mask),
            "base_vs_candidate_empty": comparison(base_a, candidate_a, mask),
            "base_vs_candidate_same_sentinel": comparison(
                base_sentinel, candidate_sentinel, mask
            ),
        },
        "reasoning": {
            "tile_immutability": "all reflector-chain reads precede the existing cluster.sync and every in-place update",
            "row_ownership": "warp w issues and consumes chain_tile[parity][w][0:32]; no other warp reads that row",
            "async_order": "wait_group retires the current parity before use; syncwarp orders the issuing warp's shared-memory consumption",
            "buffer_reuse": "the unchanged loop-bottom __syncthreads completes current-row consumption before parity is reused two iterations later",
            "workspace": "replay reads active blocks' lanes 0:32 only; all other torch.empty reflector elements are intentionally unwritten",
        },
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
