"""Research-only whole-batch owned routes for the mixed n1024 row.

Run with ``CUDA_VISIBLE_DEVICES=2``.  This module never patches submission.py
and never creates a CUDA stream.
"""

from __future__ import annotations

import gc
import statistics
import sys
from collections import Counter

import torch

sys.path.insert(0, "/home/zhongmingy/repos/eigh-submission")

import reference as ref
import submission as s
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


def mixed_labels(batch: int, n: int, seed: int) -> torch.Tensor:
    """Replay only the generator operations preceding mixed profile labels."""
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    # generate_input consumes the base normal matrix before multinomial labels.
    torch.randn(
        (batch, n, n),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    weights = torch.tensor(ref._MIXED_WEIGHTS, device="cuda")
    labels = torch.multinomial(
        weights, batch, replacement=True, generator=generator
    )
    if batch >= 2:
        dense = labels == 0
        if not bool(dense.any()):
            position = int(
                torch.randint(0, batch, (1,), device="cuda", generator=generator)
            )
            labels[position] = 0
        elif bool(dense.all()):
            position = int(
                torch.randint(0, batch, (1,), device="cuda", generator=generator)
            )
            labels[position] = int(
                torch.randint(
                    1,
                    len(ref._MIXED_PROFILES),
                    (1,),
                    device="cuda",
                    generator=generator,
                )
            )
    return labels


@torch.no_grad()
def generic_owned(data: torch.Tensor):
    """Adaptive two-level split, with the current owned n256 leaves."""

    def orthogonalize(matrix: torch.Tensor, **kwargs):
        if matrix.shape[-2] == 1024 and matrix.shape[-1] == 512:
            return s._e084_cholesky_orthonormalize512(matrix, **kwargs)
        if matrix.shape[-2] == 512 and matrix.shape[-1] == 256:
            return s._e084_cholesky_orthonormalize256(matrix, **kwargs)
        return s.cholesky_orthonormalize(matrix, **kwargs)

    return s.spectral_split_eigh_2048(
        data,
        sign_iterations=6,
        range_iterations=6,
        reorthogonalize_every=3,
        lanczos_steps=3,
        boundary_width=48,
        newton_steps=1,
        newton_precision="highest",
        rayleigh_values=True,
        split_levels=2,
        child_boundary_width=32,
        child_sign_iterations=8,
        child_range_iterations=8,
        child_lanczos_steps=5,
        leaf_solver=lambda matrix: s.owned_eigh_n256(
            matrix,
            reduction_precision="tf32x3",
            backtransform_precision="highest",
            repair_gap=1.0e-3,
        ),
        low_precision_sign=True,
        asymmetric_high_iterations=0,
        asymmetric_direct_complement=True,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize,
    )


@torch.no_grad()
def cheap_trace_stats(matrix: torch.Tensor, **_):
    """No local eigensolver: trace center and conservative Frobenius bounds."""
    trace_center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    radius = matrix.square().sum(dim=(-2, -1)).sqrt().clamp_min(1.0e-20)
    return trace_center, -radius, radius


@torch.no_grad()
def child_lanczos_noeigh(matrix: torch.Tensor, **_):
    """Five-step fused Lanczos with small Gershgorin bounds, no system eigh."""
    batch = matrix.shape[0]
    diagonal = torch.empty((batch, 5), device=matrix.device)
    off_diagonal = torch.empty((batch, 4), device=matrix.device)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    s._e192_n512_lanczos5_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (matrix, diagonal, off_diagonal, dense_flags),
    )
    radii = torch.zeros_like(diagonal)
    radii[:, :-1] += off_diagonal.abs()
    radii[:, 1:] += off_diagonal.abs()
    lower = (diagonal - radii).amin(dim=1)
    upper = (diagonal + radii).amax(dim=1)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    return center, lower, upper


@torch.no_grad()
def manual_owned(
    data: torch.Tensor,
    *,
    child_stats=child_lanczos_noeigh,
    low_precision_sign: bool = True,
    ridge_floor: float = 0.0,
    range_iterations: tuple[int, int] = (6, 8),
    ridge_schedule: tuple[float, ...] | None = None,
    two_pass_ridge: tuple[float, float] | None = None,
    boundary: int = 0,
    risk_repair_rank: int = 0,
):
    """The dense owned core without any boundary system-eigh window."""

    root_state = {"index": 0}
    child_state = {"index": 0}

    def apply_ridge(kwargs, state):
        if two_pass_ridge is not None:
            kwargs["passes"] = 2
            kwargs["ridge"] = two_pass_ridge[0]
            kwargs["final_ridge"] = two_pass_ridge[1]
        elif ridge_schedule is not None:
            index = min(state["index"], len(ridge_schedule) - 1)
            state["index"] += 1
            kwargs["ridge"] = ridge_schedule[index]
            kwargs["final_ridge"] = ridge_schedule[index] * 0.01
        elif ridge_floor:
            kwargs["ridge"] = max(float(kwargs.get("ridge", 0.0)), ridge_floor)
            kwargs["final_ridge"] = max(
                float(kwargs.get("final_ridge", 0.0)), ridge_floor * 0.01
            )

    def root_orthogonalize(matrix: torch.Tensor, **kwargs):
        apply_ridge(kwargs, root_state)
        return s._e084_cholesky_orthonormalize512(matrix, **kwargs)

    def child_orthogonalize(matrix: torch.Tensor, **kwargs):
        apply_ridge(kwargs, child_state)
        return s._e084_cholesky_orthonormalize256(matrix, **kwargs)

    return s.dense512_manual_eigh(
        data,
        root_sign=6,
        root_range=range_iterations[0],
        root_reorth=3,
        child_sign=8,
        child_range=range_iterations[1],
        child_reorth=4,
        boundary=boundary,
        root_lanczos=3,
        child_lanczos=5,
        power_range=False,
        child_power_range=False,
        final_newton_steps=1,
        leaf_eigh_fn=s._dense1024_leaf_eigh,
        root_orthogonalize_fn=root_orthogonalize,
        child_orthogonalize_fn=child_orthogonalize,
        root_lanczos_stats_fn=s._e189_fused_n1024_lanczos3,
        child_lanczos_stats_fn=child_stats,
        root_low_precision_sign=low_precision_sign,
        child_low_precision_sign=low_precision_sign,
        root_asymmetric_high_iterations=1,
        root_asymmetric_direct_complement=False,
        root_asymmetric_normalize_high=True,
        child_asymmetric_high_iterations=0,
        child_asymmetric_direct_complement=True,
        child_asymmetric_normalize_high=False,
        rayleigh_values=True,
        risk_repair_rank=risk_repair_rank,
        risk_repair_fraction=1 if risk_repair_rank else 0,
    )


def manual_owned_nobound(data: torch.Tensor):
    return manual_owned(data)


def manual_owned_fp32(data: torch.Tensor):
    return manual_owned(data, low_precision_sign=False)


def manual_owned_cheap_fp32(data: torch.Tensor):
    return manual_owned(
        data, child_stats=cheap_trace_stats, low_precision_sign=False
    )


def manual_owned_robust(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        ridge_floor=1.0e-3,
        range_iterations=(9, 12),
    )


def manual_owned_robust_r1e4(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        ridge_floor=1.0e-4,
        range_iterations=(9, 12),
    )


def manual_owned_robust_ritz(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=child_lanczos_noeigh,
        low_precision_sign=False,
        ridge_floor=1.0e-4,
        range_iterations=(9, 12),
    )


def manual_owned_robust_more(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        ridge_floor=1.0e-4,
        range_iterations=(12, 16),
    )


def manual_owned_scheduled(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        range_iterations=(9, 12),
        ridge_schedule=(1.0e-3, 1.0e-4, 1.0e-5, 1.0e-5),
    )


def manual_owned_cqr2(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        range_iterations=(9, 12),
        two_pass_ridge=(1.0e-3, 1.0e-5),
    )


def manual_owned_cqr2_safe(data: torch.Tensor):
    return manual_owned(
        data,
        child_stats=cheap_trace_stats,
        low_precision_sign=False,
        range_iterations=(9, 12),
        two_pass_ridge=(1.0e-3, 2.0e-4),
    )


@torch.no_grad()
def manual_owned_repaired(data: torch.Tensor):
    """All-matrix owned n256 RR at child and global split boundaries."""
    original_eigh = torch.linalg.eigh

    def owned_eigh(matrix: torch.Tensor, *args, **kwargs):
        if matrix.shape[-1] == 256 and matrix.dtype == torch.float32:
            vectors, values = s.owned_eigh_n256(
                matrix,
                reduction_precision="tf32x3",
                backtransform_precision="highest",
                repair_gap=1.0e-3,
            )
            return values, vectors
        if matrix.shape[-1] == 512 and matrix.dtype == torch.float32:
            vectors, values = s._e095_owned_exact512(matrix)
            return values, vectors
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = owned_eigh
    try:
        return manual_owned(
            data,
            child_stats=cheap_trace_stats,
            low_precision_sign=False,
            range_iterations=(9, 12),
            two_pass_ridge=(1.0e-3, 2.0e-4),
            boundary=128,
            risk_repair_rank=512,
        )
    finally:
        torch.linalg.eigh = original_eigh


@torch.no_grad()
def one_level_owned(
    data: torch.Tensor,
    *,
    sign_iterations: int = 6,
    cqr_passes: int = 2,
    cqr_ridge: float = 1.0e-3,
    cqr_final_ridge: float = 2.0e-4,
):
    """One adaptive n1024 split followed by two owned n512 leaves."""

    def robust_root(matrix: torch.Tensor, **kwargs):
        kwargs["passes"] = cqr_passes
        kwargs["ridge"] = cqr_ridge
        kwargs["final_ridge"] = cqr_final_ridge
        return s._e084_cholesky_orthonormalize512(matrix, **kwargs)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis, leaves = s.spectral_split_fast_cholesky(
            data,
            sign_iterations=sign_iterations,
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
            lanczos_stats_fn=s._e189_fused_n1024_lanczos3,
            low_precision_sign=False,
            asymmetric_high_iterations=1,
            asymmetric_direct_complement=False,
            asymmetric_normalize_high=True,
        )
        leaf_vectors, leaf_values = s._e095_owned_exact512(leaves)
        batch = data.shape[0]
        vectors = torch.cat(
            (
                basis[:, :, :512] @ leaf_vectors[:batch],
                basis[:, :, 512:] @ leaf_vectors[batch:],
            ),
            dim=2,
        )
        eye = torch.eye(1024, device=data.device).expand(batch, -1, -1)
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, 1024, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def one_level_owned_repair(data: torch.Tensor, half_width: int):
    """Repair only the root split boundary with a local Rayleigh--Ritz solve."""
    vectors, values = one_level_owned(data)
    begin = 512 - half_width
    end = 512 + half_width
    window = vectors[:, :, begin:end]
    projected = window.mT @ data @ window
    local_values, local_rotation = torch.linalg.eigh(projected)
    vectors = vectors.clone()
    values = values.clone()
    vectors[:, :, begin:end] = window @ local_rotation
    values[:, begin:end] = local_values
    return vectors, values


@torch.no_grad()
def one_level_householder(data: torch.Tensor):
    """Re-QR the candidate low span with the owned n1024 compact-WY path."""
    def robust_root(matrix: torch.Tensor, **kwargs):
        kwargs["passes"] = 2
        kwargs["ridge"] = 1.0e-3
        kwargs["final_ridge"] = 2.0e-4
        return s._e084_cholesky_orthonormalize512(matrix, **kwargs)

    rough_basis, _ = s.spectral_split_fast_cholesky(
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
        lanczos_stats_fn=s._e189_fused_n1024_lanczos3,
        low_precision_sign=False,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=True,
    )
    basis = torch.linalg.qr(
        rough_basis[:, :, :512].contiguous(), mode="complete"
    ).Q
    transformed = basis.mT @ data @ basis
    leaves = torch.cat(
        (transformed[:, :512, :512], transformed[:, 512:, 512:]), dim=0
    ).contiguous()
    leaf_vectors, leaf_values = s._e095_owned_exact512(leaves)
    batch = data.shape[0]
    vectors = torch.cat(
        (
            basis[:, :, :512] @ leaf_vectors[:batch],
            basis[:, :, 512:] @ leaf_vectors[batch:],
        ),
        dim=2,
    )
    values = torch.cat(
        (leaf_values[:batch], leaf_values[batch:]), dim=1
    )
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 1024, -1))
    return vectors, values


@torch.no_grad()
def walsh_one_level_owned(data: torch.Tensor):
    """Owned root split with deterministic dense Walsh rather than coordinate seeds."""
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        median, lower, upper = s._e189_fused_n1024_lanczos3(data)
        trace = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        spectral_scale = torch.maximum(lower.abs(), upper.abs()).clamp_min(1.0e-20)
        center = torch.where(
            (lower >= -1.0e-2 * spectral_scale)
            | (upper <= 1.0e-2 * spectral_scale),
            median,
            trace,
        )
        radius = torch.maximum((lower - center).abs(), (upper - center).abs())
        radius = radius.clamp_min(1.0e-20) * 1.2
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        sign = (data - center[:, None, None] * eye) / radius[:, None, None]
        for _ in range(6):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = 0.5 * (eye - sign)

        row = torch.arange(n, device=data.device, dtype=torch.int64)[:, None]
        column = torch.arange(n, device=data.device, dtype=torch.int64)[None, :]
        parity = row & column
        parity = torch.bitwise_xor(parity, parity >> 8)
        parity = torch.bitwise_xor(parity, parity >> 4)
        parity = torch.bitwise_xor(parity, parity >> 2)
        parity = torch.bitwise_xor(parity, parity >> 1) & 1
        walsh = torch.where(parity == 0, 1.0, -1.0) / n**0.5
        low = projector @ walsh[:, :512].expand(batch, -1, -1)
        for _ in range(3):
            low = s._e084_cholesky_orthonormalize512(
                low,
                passes=2,
                ridge=1.0e-4,
                final_ridge=1.0e-6,
            )
            low = projector @ low
        low = s._e084_cholesky_orthonormalize512(
            low,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-6,
        )
        high_seed = walsh[:, 512:].expand(batch, -1, -1)
        high = high_seed - low @ (low.mT @ high_seed)
        high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
        high = s._e084_cholesky_orthonormalize512(
            high,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-6,
        )
        basis = torch.cat((low, high), dim=2)
        transformed = basis.mT @ data @ basis
        leaves = torch.cat(
            (transformed[:, :512, :512], transformed[:, 512:, 512:]), dim=0
        ).contiguous()
        leaf_vectors, leaf_values = s._e095_owned_exact512(leaves)
        vectors = torch.cat(
            (
                low @ leaf_vectors[:batch],
                high @ leaf_vectors[batch:],
            ),
            dim=2,
        )
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def profile_residuals(data, output, labels):
    q, values = output
    residual = (data @ q - q * values[:, None, :]).abs().sum(dim=1).amax(dim=1)
    scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    scaled = residual / (torch.finfo(torch.float32).eps * 1024 * scale)
    grouped = {}
    for index, profile in enumerate(ref._MIXED_PROFILES):
        mask = torch.tensor(labels, device=data.device) == index
        if bool(mask.any()):
            grouped[profile] = float(scaled[mask].amax())
    worst = torch.topk(scaled, 10)
    return grouped, [
        (int(i), ref._MIXED_PROFILES[labels[int(i)]], float(v))
        for v, i in zip(worst.values, worst.indices)
    ]


def timed(function, data: torch.Tensor, repeats: int = 5):
    output = function(data)
    torch.cuda.synchronize()
    del output
    values = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function(data)
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end))
        del output
    return statistics.median(values), values


@torch.no_grad()
def main() -> None:
    assert torch.cuda.current_device() == 0
    batch, n, declared_seed = 60, 1024, 770002
    seed = benchmark_input_seed(declared_seed)
    print(f"declared_seed={declared_seed} evaluator_seed={seed}", flush=True)
    labels = mixed_labels(batch, n, seed).cpu().tolist()
    counts = Counter(ref._MIXED_PROFILES[index] for index in labels)
    print(f"labels={labels}")
    print(f"profile_counts={dict(counts)}", flush=True)
    data = generate_input(batch, n, 2, seed, "mixed")
    masks = s.mixed_profile_masks(data)
    print(
        "inferred_counts="
        + str({name: int(mask.sum()) for name, mask in masks.items()}),
        flush=True,
    )
    flags, repeated = s._e094_fused_n1024_route(data)
    print(
        f"route_flags={flags} repeated_count={int(repeated.sum())}",
        flush=True,
    )

    routes = (
        ("one_level_cholesky", one_level_owned),
        ("one_level_householder", one_level_householder),
    )
    for name, function in routes:
        try:
            median, samples = timed(function, data, repeats=5)
            print(f"timing {name}: median={median:.6f} samples={samples}", flush=True)
            output = function(data)
            finite = torch.isfinite(output[0]).all(dim=(-2, -1)) & torch.isfinite(
                output[1]
            ).all(dim=-1)
            if not bool(finite.all()):
                failed = torch.nonzero(~finite).flatten().cpu().tolist()
                failed_profiles = [ref._MIXED_PROFILES[labels[i]] for i in failed]
                print(
                    f"nonfinite {name}: indices={failed} profiles={failed_profiles}",
                    flush=True,
                )
                kept = torch.nonzero(finite).flatten()
                kept_labels = [labels[i] for i in kept.cpu().tolist()]
                if kept.numel():
                    grouped, worst = profile_residuals(
                        data[kept],
                        (output[0][kept], output[1][kept]),
                        kept_labels,
                    )
                    print(
                        f"finite_fp32_scaled_eigen {name}: profiles={grouped} "
                        f"worst={worst}",
                        flush=True,
                    )
            else:
                grouped, worst = profile_residuals(data, output, labels)
                print(
                    f"fp32_scaled_eigen {name}: profiles={grouped} worst={worst}",
                    flush=True,
                )
            good, message = check_implementation(data, output)
            print(f"check {name}: {good} {message}", flush=True)
            del output
        except Exception as error:
            print(f"failure {name}: {type(error).__name__}: {error}", flush=True)
        gc.collect()


if __name__ == "__main__":
    main()
