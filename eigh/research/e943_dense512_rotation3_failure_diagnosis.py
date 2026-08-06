"""Diagnose the finite-residual dense512 failure exposed by rotation 3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "67e0bdeefdc720f910ae4371beddbc364d667a445deb4f4048957bf7eaf19d2c"
RESULT = ROOT / "results/e943_dense512_rotation3_failure_67e0bdee.json"


def probe_scores(data, vectors, values, count):
    probes = sub._rademacher_probes(512, count, data.device)
    rhs = probes[None].expand(data.shape[0], -1, -1)
    q_probe = vectors @ rhs
    q_scaled = vectors @ (values[:, :, None] * rhs)
    residual = data @ q_probe - q_scaled
    source = data @ rhs
    return (
        residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    declared = _combine(1029, 3)
    data = generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )
    vectors, values = sub.custom_kernel(data)
    torch.cuda.synchronize()
    baseline_check = list(check_implementation(data, (vectors, values)))

    # Full FP64 checker-aligned diagnostics are affordable for the single
    # failed row and reveal which spectral boundary must be guarded.
    suspect = 482
    a = data[suspect : suspect + 1]
    q = vectors[suspect : suspect + 1]
    l = values[suspect : suspect + 1]
    residual = a.double() @ q.double() - q.double() * l.double()[:, None, :]
    matrix_scale = a.double().abs().sum(dim=1).amax(dim=1)
    column_scores = residual.abs().sum(dim=1)[0] / matrix_scale[0]
    worst_values, worst_indices = column_scores.topk(16)
    negative_count = int((l[0] < 0).sum())

    scores = {}
    for count in (1, 2, 4, 8, 16):
        score = probe_scores(data, vectors, values, count)
        scores[str(count)] = {
            "suspect": float(score[suspect]),
            "median": float(score.median()),
            "maximum": float(score.max()),
            "suspect_rank_descending": int((score > score[suspect]).sum()) + 1,
            "quantile_0_99": float(torch.quantile(score, 0.99)),
            "quantile_0_999": float(torch.quantile(score, 0.999)),
        }

    safe_vectors, safe_values = sub._e083_dense512_impl(
        a.contiguous(), safe_split=True
    )
    safe_check = list(
        check_implementation(a, (safe_vectors, safe_values))
    )
    exact_values, exact_vectors = torch.linalg.eigh(a)
    exact_check = list(
        check_implementation(a, (exact_vectors, exact_values))
    )
    result = {
        "experiment": "E943 dense512 rotation3 finite-residual diagnosis",
        "submission_sha256": digest,
        "declared_seed": declared,
        "baseline_checker": baseline_check,
        "suspect_matrix": suspect,
        "negative_count": negative_count,
        "worst_column_indices": [int(x) for x in worst_indices.cpu()],
        "worst_column_relative_l1": [float(x) for x in worst_values.cpu()],
        "worst_offsets_from_negative_boundary": [
            int(x) - negative_count for x in worst_indices.cpu()
        ],
        "probe_scores": scores,
        "safe_split_checker": safe_check,
        "exact_checker": exact_check,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
