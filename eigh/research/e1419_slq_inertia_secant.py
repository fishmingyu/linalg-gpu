"""E1419: SLQ initialization plus batched sign-trace secant correction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1419_slq_inertia_secant.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def effective_rank(matrix, center, lower, upper, iterations):
    n = matrix.shape[-1]
    radius = torch.maximum((lower - center).abs(),
                           (upper - center).abs()).clamp_min(1.0e-20) * 1.2
    estimate = sub._shift_scale_symmetric(matrix, center, radius)
    for _ in range(iterations):
        square = estimate @ estimate
        estimate = torch.baddbmm(
            estimate, estimate, square, beta=1.5, alpha=-0.5
        )
    return 0.5 * (n - estimate.diagonal(dim1=-2, dim2=-1).sum(dim=-1))


def exact_rank(values, center):
    return (values < center[:, None]).sum(dim=-1)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    selected = [i for i, p in enumerate(profiles)
                if p in ("psd", "rankdef", "nearrank")]
    data = exact.index_select(
        0, torch.tensor(selected, device=exact.device)
    ).contiguous()
    labels = [profiles[i] for i in selected]
    values = torch.linalg.eigvalsh(data)
    center0, lower, upper = sub.stochastic_lanczos_stats(
        data, steps=32, probes=8
    )
    n = data.shape[-1]
    width = upper - lower
    variants = []
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    for iterations in (7, 10, 14):
        for delta_ranks in (8.0, 16.0, 32.0):
            delta = delta_ranks * width / float(n)
            low_center, high_center = center0 - delta, center0 + delta
            joined_data = torch.cat((data, data), dim=0)
            joined_center = torch.cat((low_center, high_center))
            joined_lower = torch.cat((lower, lower))
            joined_upper = torch.cat((upper, upper))
            ranks = effective_rank(
                joined_data, joined_center, joined_lower, joined_upper,
                iterations,
            )
            low_rank, high_rank = ranks[:data.shape[0]], ranks[data.shape[0]:]
            denominator = (high_rank - low_rank).clamp_min(1.0e-3)
            corrected = low_center + (n / 2 - low_rank) * (
                high_center - low_center
            ) / denominator
            corrected = torch.maximum(lower, torch.minimum(upper, corrected))
            rank0 = exact_rank(values, center0)
            rank1 = exact_rank(values, corrected)
            errors0 = (rank0 - n // 2).cpu().tolist()
            errors1 = (rank1 - n // 2).cpu().tolist()
            row = {
                "iterations": iterations,
                "delta_ranks": delta_ranks,
                "initial_errors": [int(x) for x in errors0],
                "corrected_errors": [int(x) for x in errors1],
                "max_abs": max(abs(int(x)) for x in errors1),
                "soft_rank_low": [float(x) for x in low_rank.cpu()],
                "soft_rank_high": [float(x) for x in high_rank.cpu()],
            }
            variants.append(row)
            print(json.dumps(row, indent=2), flush=True)
    torch.set_float32_matmul_precision(previous)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1419 SLQ plus inertia secant",
        "submission_sha256": EXPECTED,
        "profiles": labels,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
