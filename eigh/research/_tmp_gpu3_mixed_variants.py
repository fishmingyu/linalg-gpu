"""Temporary GPU3 harness for mixed512 candidate decomposition.

This file is intentionally not imported by the submission.  It exists only to
compare isolated research variants without editing submission.py.
"""

from __future__ import annotations

import argparse
import time

import torch

import submission as s
from reference import check_implementation, generate_input


_TRIDIAG24_NAME = "gpu3_tridiag_twisted512_step24"


@torch.no_grad()
def _clustered_perm43(matrix):
    """Research equivalent of rotating the projector seed columns by 43."""
    batch, n, _ = matrix.shape
    rank = 170
    permutation = torch.roll(torch.arange(n, device=matrix.device), -43)
    permuted = matrix.index_select(2, permutation)
    eye = torch.eye(n, device=matrix.device)[:, permutation]
    low = 0.5 * (eye[None, :, :rank] - permuted[:, :, :rank])
    high = 0.5 * (eye[None, :, rank:] + permuted[:, :, rank:])
    low = s.cholesky_orthonormalize(
        low.contiguous(), passes=1, ridge=1e-6, inverse_precision="high"
    )
    high = s.cholesky_orthonormalize(
        high.contiguous(), passes=1, ridge=1e-6, inverse_precision="high"
    )
    low = torch.baddbmm(low, matrix, low, beta=0.5, alpha=-0.5)
    high = torch.baddbmm(high, matrix, high, beta=0.5, alpha=0.5)
    low = s.cholesky_orthonormalize(
        low, passes=1, ridge=1e-7, inverse_precision="high"
    )
    high = s.cholesky_orthonormalize(
        high, passes=1, ridge=1e-7, inverse_precision="high"
    )
    vectors = torch.cat((low, high), dim=-1)
    vectors = torch.baddbmm(
        vectors, vectors, vectors.mT @ vectors, beta=1.5, alpha=-0.5
    )
    values = torch.cat((
        -torch.ones((batch, rank), device=matrix.device),
        torch.ones((batch, n-rank), device=matrix.device),
    ), dim=1)
    return vectors, values


def _tridiag24_kernel():
    source = (
        s._TRIDIAG_TWISTED512_SOURCE
        .replace("for (int step = 0; step < 30; ++step)",
                 "for (int step = 0; step < 24; ++step)")
        .replace("tridiag_twisted512", _TRIDIAG24_NAME)
    )
    return s.CUDAKernel(
        s._fast_nvrtc_compile(source, _TRIDIAG24_NAME), _TRIDIAG24_NAME
    )


@torch.no_grad()
def _repair_cluster128_three_cqr(tridiagonal, vectors, values, *, newton=False):
    batch = vectors.shape[0]
    rest = vectors[:, :, 128:]
    basis = torch.empty(
        (batch, 512, 128), device=vectors.device, dtype=torch.float32
    )
    total = basis.numel()
    s._e095_rademacher128_kernel[(s.triton.cdiv(total, 256),)](
        basis, total=total, num_warps=8, num_stages=1
    )
    basis = basis - rest @ (rest.mT @ basis)
    basis = s._e095_cqr128(basis, 1.0e-4)
    basis = s._e095_cqr128(basis, 0.0)
    basis = basis - rest @ (rest.mT @ basis)
    basis = s._e095_cqr128(basis, 0.0)
    # The previously tested reduction replaced the fourth CQR by projection.
    basis = basis - rest @ (rest.mT @ basis)
    if newton:
        gram = basis.mT @ basis
        basis = torch.baddbmm(basis, basis, gram, beta=1.5, alpha=-0.5)

    repaired_values = (basis * (tridiagonal @ basis)).sum(dim=1)
    scale = values.abs().amax(dim=1).clamp_min(1.0e-30)
    clustered = (values[:, 127] - values[:, 0]).abs() <= 1.0e-4 * scale
    first_vectors = torch.where(clustered[:, None, None], basis, vectors[:, :, :128])
    first_values = torch.where(clustered[:, None], repaired_values, values[:, :128])
    output_vectors = torch.cat((first_vectors, rest), dim=2)
    output_values = torch.cat((first_values, values[:, 128:]), dim=1)
    output_values, order = output_values.sort(dim=1)
    output_vectors = output_vectors.gather(2, order[:, None, :].expand(-1, 512, -1))
    return output_vectors, output_values


@torch.no_grad()
def _solve_exact_structured(data, masks, *, sturm24: bool, repair3: bool = False, repair3n: bool = False):
    lowrank = masks["lowrank"]
    spectrum = masks["spectrum"]
    band_mask = masks["band"]
    dense_exact_mask = lowrank | spectrum
    dense_exact = data[dense_exact_mask].contiguous()
    band_input = data[band_mask].contiguous()

    reduced, panels = s.dense_to_band32(dense_exact, precision="tf32x3")
    common_band = torch.cat((reduced, band_input), dim=0)
    tridiagonal, reflectors = s._e095_band32_reduce(common_band)
    count = common_band.shape[0]
    vectors = torch.empty_like(common_band)
    values = torch.empty((count, 512), device=data.device, dtype=torch.float32)
    workspace = torch.empty_like(common_band)
    kernel = _tridiag24_kernel() if sturm24 else s._tridiag_twisted512_kernel()
    kernel.launch(
        (count, 1, 1), (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )

    # Only low-rank rows contain the 128-wide near-null cluster.  Preserve the
    # original ordering of dense_exact while repairing that subset.
    local_lowrank = lowrank[dense_exact_mask]
    common_lowrank = torch.cat(
        (local_lowrank, torch.zeros_like(band_mask[band_mask])), dim=0
    )
    if bool(common_lowrank.any().item()):
        if repair3n:
            repair_fn = lambda a, b, c: _repair_cluster128_three_cqr(
                a, b, c, newton=True
            )
        else:
            repair_fn = _repair_cluster128_three_cqr if repair3 else s._e095_repair_cluster128
        repaired_q, repaired_l = repair_fn(
            tridiagonal[common_lowrank].contiguous(),
            vectors[common_lowrank].contiguous(),
            values[common_lowrank].contiguous(),
        )
        vectors[common_lowrank] = repaired_q
        values[common_lowrank] = repaired_l

    dense_count = dense_exact.shape[0]
    if band_input.shape[0]:
        band_slice = slice(dense_count, count)
        vectors[band_slice] = s._band16_repair_twisted512(
            vectors[band_slice].contiguous(),
            values[band_slice].contiguous(),
            gap=1.0e-4,
        )

    vectors = s._e095_band32_backtransform(vectors, reflectors)
    dense_vectors = s.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    )

    out_q = torch.empty_like(data)
    out_l = torch.empty((data.shape[0], 512), device=data.device)
    out_q[dense_exact_mask] = dense_vectors
    out_l[dense_exact_mask] = values[:dense_count]
    out_q[band_mask] = vectors[dense_count:]
    out_l[band_mask] = values[dense_count:]
    return out_q, out_l


@torch.no_grad()
def candidate(data, *, sturm24: bool, repeated72: bool, cluster_safety: bool = False, cluster_perm: bool = False, repair3: bool = False, repair3n: bool = False):
    masks = s.mixed_profile_masks(data)
    dense = masks["dense"]
    repeated = masks["repeated"]
    clustered = masks["clustered"]
    psd = masks["psd"]
    rowscale = masks["rowscale"]
    exact = masks["lowrank"] | masks["spectrum"] | masks["band"]

    q = torch.empty_like(data)
    l = torch.empty((data.shape[0], 512), device=data.device)
    exact_q, exact_l = _solve_exact_structured(
        data, masks, sturm24=sturm24, repair3=repair3, repair3n=repair3n
    )
    q[exact], l[exact] = exact_q[exact], exact_l[exact]

    dense_input = data[dense].contiguous()
    if dense_input.shape[0]:
        q[dense], l[dense] = s.mixed_dense_fast(
            dense_input, hybrid_solver=s.hybrid_eigh_512
        )
    repeated_input = data[repeated].contiguous()
    if repeated_input.shape[0]:
        q[repeated], l[repeated] = s.mixed_repeated_krylov_eigh(
            repeated_input, seed_width=72 if repeated72 else 80
        )
    clustered_input = data[clustered].contiguous()
    if clustered_input.shape[0]:
        q[clustered], l[clustered] = (
            _clustered_perm43(clustered_input)
            if cluster_perm else s.clustered_eigh_512(clustered_input)
        )
        if cluster_safety:
            cluster_q = q[clustered].contiguous()
            cluster_gram = cluster_q.mT @ cluster_q
            q[clustered] = torch.baddbmm(
                cluster_q, cluster_q, cluster_gram, beta=1.5, alpha=-0.5
            )
    psd_input = data[psd].contiguous()
    rowscale_input = data[rowscale].contiguous()
    if psd_input.shape[0] and rowscale_input.shape[0]:
        (pq, pl), (rq, rl) = s.mixed_psd_rowscale_fused(
            psd_input, rowscale_input, qr_module=None
        )
        q[psd], l[psd] = pq, pl
        q[rowscale], l[rowscale] = rq, rl
    else:
        remaining = torch.cat((psd_input, rowscale_input), dim=0)
        if remaining.shape[0]:
            rl, rq = torch.linalg.eigh(remaining)
            split = psd_input.shape[0]
            q[psd], l[psd] = rq[:split], rl[:split]
            q[rowscale], l[rowscale] = rq[split:], rl[split:]

    return s._certify_eigh_output(
        data, q, l,
        ((1, 4, -8, 9), (5, 8, -8, 9),
         (3, 4, -32, 9), (13, 16, -8, 9)),
        eigen_margin=0.995,
    )


def row_metrics(x, output):
    q, values = output
    q64 = q.double()
    x64 = x.double()
    values64 = values.double()
    epsn = torch.finfo(torch.float32).eps * 512
    orth = torch.linalg.matrix_norm(
        q64.mT @ q64 - torch.eye(512, device=x.device, dtype=torch.double),
        ord=1, dim=(-2, -1),
    ) / epsn
    eigen = torch.linalg.matrix_norm(
        x64 @ q64 - q64 * values64[:, None, :],
        ord=1, dim=(-2, -1),
    ) / (epsn * torch.linalg.matrix_norm(x64, ord=1, dim=(-2, -1)))
    return eigen, orth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("baseline", "exact", "exact_safe", "exact_perm", "sturm24", "repeat72", "both", "repair3", "sturm_repair3", "sturm_repair3n", "all3", "sturm24_safe"), required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--timing-seed", type=int)
    args = parser.parse_args()
    sturm24 = args.variant in ("sturm24", "both", "sturm_repair3", "sturm_repair3n", "all3", "sturm24_safe")
    repeated72 = args.variant in ("repeat72", "both", "all3")
    repair3 = args.variant in ("repair3", "sturm_repair3", "all3")
    repair3n = args.variant == "sturm_repair3n"
    cluster_safety = args.variant in ("exact_safe", "sturm24_safe")
    cluster_perm = args.variant == "exact_perm"

    def run(x):
        if args.variant == "baseline":
            return s.custom_kernel(x)
        return candidate(
            x, sturm24=sturm24, repeated72=repeated72,
            cluster_safety=cluster_safety, cluster_perm=cluster_perm,
            repair3=repair3, repair3n=repair3n,
        )

    # Compile/warm all kernels before correctness/timing.
    warm = generate_input(640, 512, 2, args.seed[0], "mixed")
    run(warm)
    torch.cuda.synchronize()
    del warm

    for seed in args.seed:
        x = generate_input(640, 512, 2, seed, "mixed")
        output = run(x)
        good, message = check_implementation(x, output)
        eigen, orth = row_metrics(x, output)
        i = int(orth.argmax())
        categories = [name for name, mask in s.mixed_profile_masks(x).items() if bool(mask[i])]
        print(
            "CHECK", args.variant, seed, good,
            f"eig={float(eigen.max()):.3f}", f"orth={float(orth.max()):.3f}",
            f"worst_row={i}", f"category={categories}", message,
            flush=True,
        )
        del x, output, eigen, orth

    if args.timing_seed is not None:
        x = generate_input(640, 512, 2, args.timing_seed, "mixed")
        for _ in range(3):
            run(x)
        durations = []
        for _ in range(12):
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            run(x)
            end.record()
            torch.cuda.synchronize()
            durations.append(start.elapsed_time(end))
        durations.sort()
        print("TIMING", args.variant, args.timing_seed, durations, "median", durations[len(durations)//2])


if __name__ == "__main__":
    main()
