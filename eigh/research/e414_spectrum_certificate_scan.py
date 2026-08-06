"""Measure boundary certificates against full checker failures for spectrum512."""

from __future__ import annotations

import json

import torch

from eval import _combine
from reference import generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e413_spectrum_finish_fuzz import GLOBAL_SEEDS


WIDTHS = (2, 4, 8, 16, 32)


@torch.no_grad()
def full_failure_mask(data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    n = data.shape[-1]
    eps_n = torch.finfo(torch.float32).eps * n
    a = data.double()
    q = vectors.double()
    l = values.double()
    scale = torch.linalg.matrix_norm(a, ord=1, dim=(-2, -1)).clamp_min(1.0e-30)
    eigen = torch.linalg.matrix_norm(a @ q - q * l[:, None, :], ord=1, dim=(-2, -1))
    gram = q.mT @ q
    eye = torch.eye(n, device=data.device, dtype=torch.float64)
    orth = torch.linalg.matrix_norm(gram - eye, ord=1, dim=(-2, -1))
    recon = torch.linalg.matrix_norm(
        (q * l[:, None, :]) @ q.mT - a, ord=1, dim=(-2, -1)
    )
    return (
        (eigen / (eps_n * scale) > 200.0)
        | (recon / (eps_n * scale) > 400.0)
        | (orth / eps_n > 100.0)
    ), {
        "eigen_max": float((eigen / (eps_n * scale)).amax()),
        "recon_max": float((recon / (eps_n * scale)).amax()),
        "orth_max": float((orth / eps_n).amax()),
    }


@torch.no_grad()
def certificate_mask(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    width: int,
) -> torch.Tensor:
    n = data.shape[-1]
    selected = vectors[:, :, n // 2 - width : n // 2 + width]
    selected_values = values[:, n // 2 - width : n // 2 + width]
    residual = data @ selected - selected * selected_values[:, None, :]
    scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen_score = residual.abs().sum(dim=1).amax(dim=1) / scale
    count = selected.shape[-1]
    eye = torch.eye(count, device=data.device)
    orth_score = (selected.mT @ selected - eye).abs().sum(dim=1).amax(dim=1)
    threshold = 0.90 * 200.0 * float(n) * torch.finfo(torch.float32).eps
    return (
        (eigen_score > threshold)
        | (orth_score > 0.002)
        | ~torch.isfinite(eigen_score)
        | ~torch.isfinite(orth_score)
    )


def main() -> None:
    totals = {
        width: {"bad": 0, "risk": 0, "false_negative": 0, "false_positive": 0}
        for width in WIDTHS
    }
    seeds = (0,) + GLOBAL_SEEDS
    for global_seed in seeds:
        seed = (
            benchmark_input_seed(770001)
            if global_seed == 0
            else benchmark_input_seed(_combine(770001, global_seed))
        )
        whole = generate_input(640, 512, 2, seed, "mixed")
        data = whole[sub.mixed_profile_masks(whole)["spectrum"]].contiguous()
        vectors, values = sub._e211_mixed_spectrum512(data)
        bad, maxima = full_failure_mask(data, vectors, values)
        row = {
            "global_seed": global_seed,
            "input_seed": seed,
            "batch": int(data.shape[0]),
            "bad": int(bad.sum()),
            "maxima": maxima,
            "certificates": {},
        }
        for width in WIDTHS:
            risk = certificate_mask(data, vectors, values, width)
            false_negative = bad & ~risk
            false_positive = risk & ~bad
            values_row = {
                "risk": int(risk.sum()),
                "false_negative": int(false_negative.sum()),
                "false_positive": int(false_positive.sum()),
            }
            row["certificates"][width] = values_row
            totals[width]["bad"] += int(bad.sum())
            totals[width]["risk"] += int(risk.sum())
            totals[width]["false_negative"] += int(false_negative.sum())
            totals[width]["false_positive"] += int(false_positive.sum())
        print(json.dumps(row), flush=True)
    print(json.dumps({"totals": totals}), flush=True)


if __name__ == "__main__":
    main()
