"""Diagnose the one-level owned mixed1024 failure by phase and profile."""

from __future__ import annotations

from collections import Counter

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels


@torch.no_grad()
def main() -> None:
    batch, n = 60, 1024
    seed = benchmark_input_seed(770002)
    data = generate_input(batch, n, 2, seed, "mixed")
    labels = mixed_labels(batch, n, seed)
    print(Counter(ref._MIXED_PROFILES[int(x)] for x in labels.cpu()))

    def robust_root(matrix: torch.Tensor, **kwargs):
        kwargs["passes"] = 2
        kwargs["ridge"] = 1.0e-3
        kwargs["final_ridge"] = 2.0e-4
        return sub._e084_cholesky_orthonormalize512(matrix, **kwargs)

    basis, leaves = sub.spectral_split_fast_cholesky(
        data,
        sign_iterations=6,
        range_iterations=12,
        reorthogonalize_every=3,
        lanczos_steps=3,
        lanczos_probes=1,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        fused_sign_update=True,
        power_range_iteration=False,
        orthogonalize_fn=robust_root,
        lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
        low_precision_sign=False,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=True,
    )
    leaf_vectors, leaf_values = sub._e095_owned_exact512(leaves)
    leaf_good, leaf_message = check_implementation(
        leaves, (leaf_vectors, leaf_values)
    )
    print(f"leaf_check={leaf_good} {leaf_message}")

    gram = basis.mT @ basis
    offdiag = basis[:, :, :512].mT @ data @ basis[:, :, 512:]
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    cross_score = offdiag.abs().sum(dim=1).amax(dim=1) / matrix_scale
    orth_score = (
        gram - torch.eye(n, device=data.device)
    ).abs().sum(dim=1).amax(dim=1)

    low_leaf = leaves[:batch]
    high_leaf = leaves[batch:]
    ql, ll = leaf_vectors[:batch], leaf_values[:batch]
    qh, lh = leaf_vectors[batch:], leaf_values[batch:]
    low_residual = (low_leaf @ ql - ql * ll[:, None, :]).abs().sum(dim=1).amax(dim=1)
    high_residual = (high_leaf @ qh - qh * lh[:, None, :]).abs().sum(dim=1).amax(dim=1)
    leaf_scale = torch.maximum(
        low_leaf.abs().sum(dim=1).amax(dim=1),
        high_leaf.abs().sum(dim=1).amax(dim=1),
    ).clamp_min(1.0e-30)
    eps = torch.finfo(torch.float32).eps
    leaf_score = torch.maximum(low_residual, high_residual) / (eps * 512 * leaf_scale)

    for index, profile in enumerate(ref._MIXED_PROFILES):
        mask = labels == index
        if not bool(mask.any()):
            continue
        print(
            f"{profile:10s} count={int(mask.sum()):2d} "
            f"cross={float(cross_score[mask].amax()):.6g} "
            f"orth={float(orth_score[mask].amax()):.6g} "
            f"leaf_scaled={float(leaf_score[mask].amax()):.6g}",
            flush=True,
        )


if __name__ == "__main__":
    main()
