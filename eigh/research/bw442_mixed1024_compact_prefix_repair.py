"""Robust compact-QR repair for the n1024 B32 rank-near prefix.

The owned B32 path loses the first 256-dimensional near-null eigenspace in
twisted inverse iteration.  E444 reconstructs that complement with two
projection cycles and four CQR passes.  Here one projection is followed by
the existing Householder compact-WY QR, padded to its native width 384.  The
leading 256 QR columns are independent of the padding and recover the same
complement without Cholesky squaring its condition number.
"""

from __future__ import annotations

import contextlib
import json
import statistics
from pathlib import Path

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e306_clustered1024_purified import clustered1024
from research.e434_direct_prefix_repair import repair as repair_prefix
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.e444_mixed1024_tuned_owned import (
    final_newton,
    masks,
    repair_ranknear,
)
from utils import clear_l2_cache


@torch.no_grad()
def compact_prefix_repair(
    tridiagonal: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    *,
    cycles: int = 1,
):
    rank = 256
    outside = vectors[:, :, rank:]
    batch = vectors.shape[0]
    basis = torch.empty((batch, 1024, rank), device=vectors.device)
    sub._e095_rademacher128_kernel[(triton.cdiv(basis.numel(), 256),)](
        basis,
        total=basis.numel(),
        num_warps=8,
        num_stages=1,
    )
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        padding = torch.eye(1024, device=vectors.device)[:, rank:384]
        for _ in range(cycles):
            basis -= outside @ (outside.mT @ basis)
            seed = torch.empty((batch, 1024, 384), device=vectors.device)
            seed[:, :, :rank] = basis
            seed[:, :, rank:] = padding
            orthogonal = sub.compact_wy_orthogonalize_1024x384(
                None,
                seed,
                complete=False,
                newton_steps=1,
                newton_precision="highest",
                paired_replay=True,
            )
            basis = orthogonal[:, :, :rank].contiguous()
        local_values = (basis * (tridiagonal @ basis)).sum(1)
        local_values, order = local_values.sort(1)
        basis = basis.gather(
            2, order[:, None, :].expand(-1, 1024, -1)
        )
        output_q = vectors.clone()
        output_l = values.clone()
        output_q[:, :, :rank] = basis
        output_l[:, :rank] = local_values
        return output_q, output_l
    finally:
        torch.set_float32_matmul_precision(old)


@torch.no_grad()
def owned_exact_compact(
    matrix: torch.Tensor,
    ranknear: torch.Tensor,
    psd: torch.Tensor,
    *,
    cycles: int = 1,
):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tridiagonal, steps=42)
    repaired_q = vectors.clone()
    repaired_l = values.clone()
    if bool(ranknear.any()):
        q, l = compact_prefix_repair(
            tridiagonal[ranknear].contiguous(),
            vectors[ranknear].contiguous(),
            values[ranknear].contiguous(),
            cycles=cycles,
        )
        repaired_q[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = repair_prefix(
            tridiagonal[psd].contiguous(),
            vectors[psd].contiguous(),
            values[psd].contiguous(),
            384,
            1,
            2,
        )
        repaired_q[psd], repaired_l[psd] = q, l
    vectors = complete_replay(repaired_q, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    if bool(ranknear.any()):
        q, l = final_newton(
            matrix[ranknear].contiguous(), vectors[ranknear].contiguous()
        )
        vectors[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = final_newton(
            matrix[psd].contiguous(), vectors[psd].contiguous()
        )
        vectors[psd], repaired_l[psd] = q, l
    return vectors, repaired_l


def paired(a, b, pairs: int) -> dict[str, object]:
    for _ in range(2):
        a(); b()
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    for pair in range(pairs):
        order = ("baseline", "candidate") if pair % 2 == 0 else (
            "candidate", "baseline"
        )
        for label in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
            begin.record(); (a if label == "baseline" else b)()
            end.record(); end.synchronize()
            samples[label].append(begin.elapsed_time(end))
    am = statistics.median(samples["baseline"])
    bm = statistics.median(samples["candidate"])
    deltas = [y - x for x, y in zip(samples["baseline"], samples["candidate"])]
    return {
        "samples_ms": samples,
        "baseline_median_ms": am,
        "candidate_median_ms": bm,
        "speedup": am / bm,
        "median_delta_ms": bm - am,
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(y < x for x, y in zip(
            samples["baseline"], samples["candidate"])),
        "pairs": pairs,
    }


@torch.no_grad()
def xsyev_candidate(matrix: torch.Tensor):
    # The current exact35 includes four cheaply recognized clustered rows.
    # Retain their proven specialist and use B32 for the remaining exact31.
    _, _, clustered, exact, ranknear, psd = masks(matrix)
    q = torch.empty_like(matrix)
    l = torch.empty(matrix.shape[:-1], device=matrix.device)
    if bool(clustered.any()):
        cq, cl = clustered1024(
            matrix[clustered].contiguous(), purification_steps=1,
            cqr_passes=1,
        )
        q[clustered], l[clustered] = cq, cl
    if bool(exact.any()):
        eq, el = owned_exact_compact(
            matrix[exact].contiguous(), ranknear[exact], psd[exact]
        )
        q[exact], l[exact] = eq, el
    # Xsyev storage is transposed by the production scatter kernel.
    matrix.copy_(q.mT)
    return matrix, l


@contextlib.contextmanager
def patched_xsyev():
    original = sub._xsyev_batched_inplace
    sub._xsyev_batched_inplace = xsyev_candidate
    try:
        yield
    finally:
        sub._xsyev_batched_inplace = original


@torch.no_grad()
def main() -> None:
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    exact35 = data[~(dense | repeated)].contiguous()
    _, _, clustered, exact, ranknear, psd = masks(exact35)

    # First isolate the replacement for E444's expensive rank-near repair.
    exact31 = exact35[exact].contiguous()
    band, _ = sub.dense_to_band32(
        exact31, precision="tf32x3", save_panels=False
    )
    tri, _ = reduce(band, 4, 1024)
    tq, tl = tridiag_solve(tri, steps=42)
    tri_rn = tri[ranknear[exact]].contiguous()
    q_rn = tq[ranknear[exact]].contiguous()
    l_rn = tl[ranknear[exact]].contiguous()
    repair_timing = paired(
        lambda: repair_ranknear(tri_rn, q_rn, l_rn, 2, 2),
        lambda: compact_prefix_repair(tri_rn, q_rn, l_rn, cycles=1),
        12,
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "counts": {
            "exact35": int(exact35.shape[0]),
            "clustered": int(clustered.sum()),
            "owned_exact": int(exact.sum()),
            "ranknear": int(ranknear.sum()),
            "psd": int(psd.sum()),
        },
        "repair_isolated": repair_timing,
    }
    print("repair", repair_timing, flush=True)

    candidate_output = xsyev_candidate(exact35.clone())
    # Undo the Xsyev storage convention for direct checking.
    checked = (candidate_output[0].mT.contiguous(), candidate_output[1])
    correctness = check_implementation(exact35, checked)
    result["exact35_correctness"] = correctness
    print("correctness", correctness, flush=True)
    if not correctness[0]:
        result["decision"] = "kill: exact35 correctness"
    else:
        exact_timing = paired(
            lambda: sub._xsyev_batched_inplace(exact35.clone()),
            lambda: xsyev_candidate(exact35.clone()),
            10,
        )
        result["exact35_paired"] = exact_timing
        print("exact35", exact_timing, flush=True)
        if exact_timing["speedup"] < 1.03:
            result["decision"] = "kill: exact35 speedup below 3%"
        else:
            def parent(candidate: bool):
                if not candidate:
                    return sub.custom_kernel(data)
                with patched_xsyev():
                    return sub.custom_kernel(data)
            parent_output = parent(True)
            result["parent_correctness"] = check_implementation(
                data, parent_output
            )
            if result["parent_correctness"][0]:
                result["parent_paired"] = paired(
                    lambda: parent(False), lambda: parent(True), 8
                )
                result["decision"] = "parent A/B complete"
            else:
                result["decision"] = "kill: parent correctness"
            print("parent", result.get("parent_paired"),
                  result["parent_correctness"], flush=True)
    path = Path("results/bw442_mixed1024_compact_prefix_repair.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
