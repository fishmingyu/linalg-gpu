"""E1648: true top-state block-secular inertia/root/vector reference."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1638_bdc_secular_reference import bdc_reference


def secular_matrices(diagonal, update, shifts):
    inverse = 1.0 / (diagonal[:, None] - shifts[None, :])
    identity = torch.eye(update.shape[1], device=update.device, dtype=update.dtype)
    return identity[None] + torch.einsum(
        "nr,ns,nk->krs", update, update, inverse
    )


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)
    sample = band[:1].contiguous()
    _, _, _, top = bdc_reference(
        sample,
        block=64,
        relative_svd_threshold=3.0e-3,
        secular_iterations=12,
        secular_method="rational",
        return_top_state=True,
    )
    diagonal = top["diagonal"][0]
    update = top["update"][0]
    rank = update.shape[1]
    n = diagonal.numel()
    target = torch.diag(diagonal) + update @ update.mT
    oracle_l, oracle_q = torch.linalg.eigh(target)

    roots = torch.arange(n, device="cuda")
    lower = diagonal.clone()
    upper_index = (roots + rank).clamp_max(n - 1)
    upper = diagonal[upper_index].clone()
    global_upper = diagonal[-1] + update.square().sum()
    upper = torch.where(roots + rank < n, upper, global_upper)
    # Keep all evaluations away from exact poles.
    positive_inf = torch.full_like(lower, torch.inf)
    negative_inf = torch.full_like(upper, -torch.inf)
    lower = torch.nextafter(lower, positive_inf)
    upper = torch.nextafter(upper, negative_inf)

    tests = {}
    for step in range(1, 41):
        midpoint = 0.5 * (lower + upper)
        secular = secular_matrices(diagonal, update, midpoint)
        secular_eigenvalues = torch.linalg.eigvalsh(secular)
        poles_below = torch.searchsorted(diagonal, midpoint, right=False)
        # Haynsworth inertia additivity for D + U U.T gives
        #   neg(A-lambda I) = neg(D-lambda I) - neg(M(lambda)),
        # where M = I + U.T (D-lambda I)^-1 U.
        count_below = poles_below - (secular_eigenvalues < 0.0).sum(dim=1)
        lower = torch.where(count_below <= roots, midpoint, lower)
        upper = torch.where(count_below <= roots, upper, midpoint)

        if step in (8, 12, 16, 20, 24, 28, 32, 36, 40):
            values = 0.5 * (lower + upper)
            final_secular = secular_matrices(diagonal, update, values)
            secular_l, secular_q = torch.linalg.eigh(final_secular)
            null_index = secular_l.abs().argmin(dim=1)
            row = torch.arange(n, device="cuda")
            coefficients = secular_q[row, :, null_index]
            numerator = update @ coefficients.mT
            vectors = numerator / (diagonal[:, None] - values[None, :])
            vectors /= torch.linalg.vector_norm(vectors, dim=0, keepdim=True)
            checker = list(
                check_implementation(
                    target.float()[None],
                    (vectors.float()[None], values.float()[None]),
                )
            )
            identity = torch.eye(n, device="cuda", dtype=torch.float64)
            eigen_residual = target @ vectors - vectors * values[None, :]
            null_abs = secular_l.abs().amin(dim=1)
            tests[str(step)] = {
                "checker": checker,
                "maximum_interval_width": float((upper - lower).max()),
                "relative_interval_width": float(
                    (upper - lower).max() / target.abs().amax().clamp_min(1.0e-30)
                ),
                "orthogonality_max": float(
                    (vectors.mT @ vectors - identity).abs().amax()
                ),
                "root_max_abs_error": float((values - oracle_l).abs().amax()),
                "root_median_abs_error": float((values - oracle_l).abs().median()),
                "eigen_residual_max": float(eigen_residual.abs().amax()),
                "eigen_residual_fro": float(
                    torch.linalg.matrix_norm(eigen_residual, ord="fro")
                ),
                "maximum_null_residual": float(null_abs.amax()),
                "median_null_residual": float(null_abs.median()),
                "minimum_null_separation": float(
                    secular_l.abs().kthvalue(2, dim=1).values.min()
                ),
            }

    report = {
        "experiment": "E1648 top-state rank-32 block-secular reference",
        "n": n,
        "rank": rank,
        "tests": tests,
        "oracle_checker": list(
            check_implementation(
                target.float()[None],
                (oracle_q.float()[None], oracle_l.float()[None]),
            )
        ),
    }
    path = ROOT / "results/e1648_block_secular_reference.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
