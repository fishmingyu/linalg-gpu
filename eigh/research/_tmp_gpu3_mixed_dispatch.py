"""Temporary GPU3 packed device-route experiment for mixed512."""

from __future__ import annotations

import argparse
import statistics

import torch
import triton
import triton.language as tl

import submission as s
from reference import check_implementation, generate_input
from utils import clear_l2_cache


@triton.jit
def _route_ids_kernel(stats, route_ids, counts, batch: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    mask = index < batch
    trace = tl.load(stats + index * 4, mask=mask, other=0.0)
    frobenius2 = tl.maximum(tl.load(stats + index * 4 + 1, mask=mask, other=1.0), 1.0e-30)
    row_min = tl.maximum(tl.load(stats + index * 4 + 2, mask=mask, other=1.0), 1.0e-30)
    row_max = tl.load(stats + index * 4 + 3, mask=mask, other=1.0)
    dynamic = row_max / row_min
    positive = trace / tl.sqrt(frobenius2)

    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6)
    rowscale = dynamic >= 1.0e6
    repeated = (dynamic < 1.8) & (tl.abs(positive) < 1.0e-4)
    clustered = (dynamic < 1.01) & (positive > 1.0)
    lowrank = (dynamic >= 1.8) & (dynamic < 3.1) & (positive > 11.0)
    psd = (dynamic >= 2.5) & (dynamic < 8.0) & (positive > 8.0) & (positive < 11.0)
    spectrum = (dynamic < 3.0) & (tl.abs(positive) < 0.2) & ~repeated
    band = (dynamic >= 3.0) & (dynamic < 100.0) & (tl.abs(positive) < 1.0)

    # lowrank, unknown, spectrum, band, dense, repeated, clustered, psd, rowscale
    route = tl.full((BLOCK,), 1, tl.int32)
    route = tl.where(band, 3, route)
    route = tl.where(spectrum, 2, route)
    route = tl.where(psd, 7, route)
    route = tl.where(lowrank, 0, route)
    route = tl.where(clustered, 6, route)
    route = tl.where(repeated, 5, route)
    route = tl.where(rowscale, 8, route)
    route = tl.where(dense, 4, route)
    tl.store(route_ids + index, route, mask=mask)
    for category in tl.static_range(9):
        amount = tl.sum(tl.where(mask & (route == category), 1, 0), axis=0)
        tl.atomic_add(counts + category, amount)


@torch.no_grad()
def exact_contiguous(dense, band, repair_prefix_count, *, sturm24=False):
    reduced, panels = s.dense_to_band32(dense, precision="tf32x3")
    common = torch.cat((reduced, band), dim=0)
    tridiagonal, reflectors = s._e095_band32_reduce(common)
    count = common.shape[0]
    vectors = torch.empty_like(common)
    values = torch.empty((count, 512), device=common.device)
    workspace = torch.empty_like(common)
    if sturm24:
        from research._tmp_gpu3_mixed_variants import _tridiag24_kernel
        tridiagonal_kernel = _tridiag24_kernel()
    else:
        tridiagonal_kernel = s._tridiag_twisted512_kernel()
    tridiagonal_kernel.launch(
        (count, 1, 1), (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    if repair_prefix_count:
        repaired_q, repaired_l = s._e095_repair_cluster128(
            tridiagonal[:repair_prefix_count].contiguous(),
            vectors[:repair_prefix_count].contiguous(),
            values[:repair_prefix_count].contiguous(),
        )
        vectors[:repair_prefix_count] = repaired_q
        values[:repair_prefix_count] = repaired_l
    dense_count = dense.shape[0]
    if band.shape[0]:
        vectors[dense_count:] = s._band16_repair_twisted512(
            vectors[dense_count:].contiguous(),
            values[dense_count:].contiguous(), gap=1.0e-4,
        )
    vectors = s._e095_band32_backtransform(vectors, reflectors)
    dense_vectors = s.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    )
    return ((dense_vectors, values[:dense_count]),
            (vectors[dense_count:], values[dense_count:]))


@torch.no_grad()
def rowscale_block_jacobi(matrix, vectors, values, cap=3.0e-4):
    # Recover the top-block and identity-tail columns from the value-sorted
    # block-diagonal basis returned by mixed_psd_rowscale_fused.
    top_support = vectors[:, :256, :].square().sum(dim=1)
    block_order = top_support.argsort(dim=1, descending=True)
    basis = vectors.gather(
        2, block_order[:, None, :].expand(-1, 512, -1)
    )
    block_values = values.gather(1, block_order)
    top = basis[:, :256, :256]
    tail = basis[:, 256:, 256:]

    coupling = tail.mT @ (matrix[:, 256:, :256] @ top)
    denominator = (
        block_values[:, :256, None] - block_values[:, None, 256:]
    ).mT
    rotation = coupling / denominator.masked_fill(
        denominator.abs() < 1.0e-4, float("inf")
    )
    rotation = rotation.clamp(-cap, cap)

    output = torch.empty_like(vectors)
    output[:, :256, :256] = top
    output[:, 256:, :256] = tail @ rotation
    output[:, :256, 256:] = -(top @ rotation.mT)
    output[:, 256:, 256:] = tail
    second_order = coupling * rotation
    corrected_values = torch.cat((
        block_values[:, :256] + second_order.sum(dim=1),
        block_values[:, 256:] - second_order.sum(dim=2),
    ), dim=1)
    corrected_values, order = corrected_values.sort(dim=1)
    output = output.gather(
        2, order[:, None, :].expand(-1, 512, -1)
    )
    return output, corrected_values


@torch.no_grad()
def mixed_psd_rowscale_rotated(psd, rowscale, cap=3.0e-4):
    bp, n, _ = psd.shape
    br = rowscale.shape[0]
    previous = torch.get_float32_matmul_precision()
    top = s._e084_cholesky_orthonormalize256(
        psd[:, :, :256].contiguous(), passes=1,
        ridge=1.0e-6, final_ridge=1.0e-8,
    )
    full = s.mixed_qr_active(
        (psd @ top).contiguous(), complete=True, module=None
    )
    torch.set_float32_matmul_precision("highest")
    full = torch.baddbmm(full, full, full.mT @ full, beta=1.5, alpha=-0.5)
    top, tail = full[:, :, :256], full[:, :, 256:]
    projected = top.mT @ psd @ top
    row_projected = rowscale[:, :256, :256].contiguous()
    leaf_q, leaf_l = s.owned_eigh_n256(
        torch.cat((projected, row_projected), dim=0),
        backtransform_precision="highest", repair_gap=1.0e-3,
    )
    psd_q = torch.cat((tail, top @ leaf_q[:bp]), dim=-1)
    psd_l = torch.cat((
        torch.zeros((bp, 256), device=psd.device), leaf_l[:bp]
    ), dim=-1)

    row_top = leaf_q[bp:]
    top_values = leaf_l[bp:]
    coupling = rowscale[:, 256:, :256] @ row_top
    denominator = top_values[:, None, :]
    rotation = coupling / denominator.masked_fill(
        denominator.abs() < 1.0e-4, float("inf")
    )
    rotation = rotation.clamp(-cap, cap)
    row_q = torch.eye(n, device=psd.device).expand(br, -1, -1).clone()
    row_q[:, :256, :256] = row_top
    row_q[:, 256:, :256] = rotation
    row_q[:, :256, 256:] = -(row_top @ rotation.mT)
    second_order = coupling * rotation
    row_l = torch.cat((
        top_values + second_order.sum(dim=1),
        -second_order.sum(dim=2),
    ), dim=1)
    row_l, order = row_l.sort(dim=1)
    row_q = row_q.gather(2, order[:, None, :].expand(-1, n, -1))
    torch.set_float32_matmul_precision(previous)
    return (psd_q, psd_l), (row_q, row_l)


@torch.no_grad()
def rowscale_input_guard(matrix, vectors, values):
    absolute = matrix.abs()
    full_scale = absolute.sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    top_error = absolute[:, 256:, :256].sum(dim=1).amax(dim=1)
    bottom_columns = absolute[:, :, 256:].sum(dim=1)
    bottom_error = (
        bottom_columns
        - absolute.diagonal(dim1=-2, dim2=-1)[:, 256:]
    ).amax(dim=1)
    omitted = torch.maximum(top_error, bottom_error)
    threshold = (
        0.995 * 200.0 * 512.0 * torch.finfo(torch.float32).eps
    )
    risk = omitted > threshold * full_scale
    if bool(risk.any().item()):
        exact_l, exact_q = torch.linalg.eigh(matrix[risk].contiguous())
        vectors = vectors.clone()
        values = values.clone()
        vectors[risk] = exact_q
        values[risk] = exact_l
    return vectors, values


@torch.no_grad()
def candidate(data, *, certify: bool, rowscale_certify: bool = True, sturm24: bool = False, rowscale_input_check: bool = False):
    _, stats = s._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.zeros((9,), device=data.device, dtype=torch.int32)
    _route_ids_kernel[(1,)](
        stats, route_ids, counts_device, batch=batch,
        BLOCK=triton.next_power_of_2(batch), num_warps=8, num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i]:starts[i+1]] for i in range(9)]
    lowrank, unknown, spectrum, band, dense, repeated, clustered, psd, rowscale = groups
    dense_exact = packed[:starts[3]]

    (exact_q, exact_l), (band_q, band_l) = exact_contiguous(
        dense_exact, band, counts[0] + counts[1], sturm24=sturm24
    )
    dense_q, dense_l = s.mixed_dense_fast(dense, hybrid_solver=s.hybrid_eigh_512)
    repeated_q, repeated_l = s.mixed_repeated_krylov_eigh(repeated)
    clustered_q, clustered_l = s.clustered_eigh_512(clustered)
    if rowscale_certify or rowscale_input_check:
        (psd_q, psd_l), (rowscale_q, rowscale_l) = s.mixed_psd_rowscale_fused(
            psd, rowscale, qr_module=None
        )
        if rowscale_input_check:
            rowscale_q, rowscale_l = rowscale_input_guard(
                rowscale, rowscale_q, rowscale_l
            )
        else:
            rowscale_q, rowscale_l = s._certify_eigh_output(
                rowscale, rowscale_q, rowscale_l,
                ((1, 4, -8, 9), (5, 8, -8, 9),
                 (3, 4, -32, 9), (13, 16, -8, 9)),
                eigen_margin=0.995,
            )
    else:
        (psd_q, psd_l), (rowscale_q, rowscale_l) = mixed_psd_rowscale_rotated(
            psd, rowscale
        )

    q = torch.empty_like(data)
    l = torch.empty((batch, 512), device=data.device)
    routed_outputs = (
        (0, starts[3], exact_q, exact_l),
        (starts[3], starts[4], band_q, band_l),
        (starts[4], starts[5], dense_q, dense_l),
        (starts[5], starts[6], repeated_q, repeated_l),
        (starts[6], starts[7], clustered_q, clustered_l),
        (starts[7], starts[8], psd_q, psd_l),
        (starts[8], starts[9], rowscale_q, rowscale_l),
    )
    for begin, end, group_q, group_l in routed_outputs:
        destination = order[begin:end]
        q[destination] = group_q
        l[destination] = group_l
    output = (q, l)
    if certify:
        output = s._certify_eigh_output(
            data, q, l,
            ((1, 4, -8, 9), (5, 8, -8, 9),
             (3, 4, -32, 9), (13, 16, -8, 9)),
            eigen_margin=0.995,
        )
    return output


def timed(fn, rounds=12):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(rounds):
        torch.cuda.synchronize(); clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = fn(); end.record(); torch.cuda.synchronize()
        values.append(begin.elapsed_time(end)); del output
    ordered = sorted(values)
    return statistics.median(values), ordered[0], values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--certify", action="store_true")
    parser.add_argument("--no-row-cert", action="store_true")
    parser.add_argument("--sturm24", action="store_true")
    parser.add_argument("--input-row-guard", action="store_true")
    parser.add_argument("--seed", type=int, action="append", default=[])
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    seeds = args.seed or [770043]
    torch.set_float32_matmul_precision("highest")
    for seed in seeds:
        data = generate_input(640, 512, 2, seed, "mixed")
        output = candidate(
            data, certify=args.certify,
            rowscale_certify=not args.no_row_cert and not args.input_row_guard,
            sturm24=args.sturm24,
            rowscale_input_check=args.input_row_guard,
        )
        print(seed, check_implementation(data, output), flush=True)
    if args.timing:
        data = generate_input(640, 512, 2, 770043, "mixed")
        print("baseline", timed(lambda: s.custom_kernel(data)))
        print("candidate", timed(lambda: candidate(
            data, certify=args.certify,
            rowscale_certify=not args.no_row_cert and not args.input_row_guard,
            sturm24=args.sturm24,
            rowscale_input_check=args.input_row_guard,
        )))


if __name__ == "__main__":
    main()
