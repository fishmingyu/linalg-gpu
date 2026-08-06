"""Actual exact31 leaf-repair attribution plus one CUDA TRSM384 candidate.

The B32 reduction, chase, tridiagonal solve, repair projection/CQR counts,
band replay, dense replay, and final Newton are unchanged.  The sole bounded
candidate replaces the two system rank-384 triangular solves inside the PSD
CQR2 repair with a warp-owned FP32 CUDA panel solve.
"""

from __future__ import annotations

import functools
import json
import statistics
from pathlib import Path

import torch
import triton

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e306_clustered1024_purified import clustered1024
from research.e310_ranknear_repair_budget import repair as repair_ranknear
from research.e434_direct_prefix_repair import repair as repair_prefix
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.e444_mixed1024_tuned_owned import final_newton, masks
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SEED = 770002
PARENT_BUDGET_MS = 49.0
AUDITED_OWNED_PARENT_MS = 95.23638153076172
NAME = "band32_psd_trsm384_warp_owned_rows32"


def event():
    return torch.cuda.Event(enable_timing=True)


@functools.cache
def trsm384_kernel():
    source = (
        sub._E084_SIMT_TRSM256_SOURCE
        .replace("constexpr int N = 256;", "constexpr int N = 384;")
        .replace("right_trsm256_strided_panel32_rows32", NAME)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def warp_owned_trsm384(matrix: torch.Tensor, lower: torch.Tensor):
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    trsm384_kernel().launch(
        (batch, triton.cdiv(rows, 32), 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows, 384, 0, 0, rows),
        shared_mem=384 * 32 * 4,
    )
    return output


@torch.no_grad()
def cqr384_warp_owned(
    matrix: torch.Tensor,
    *,
    passes: int,
    ridge: float,
    final_ridge: float,
):
    result = matrix
    eye = torch.eye(384, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    for pass_index in range(passes):
        gram = result.mT @ result
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram = gram + pass_ridge * scale[:, None, None] * eye
        lower = torch.linalg.cholesky(gram)
        result = warp_owned_trsm384(result, lower)
    return result


@torch.no_grad()
def repair_psd_candidate(tridiagonal, vectors, values):
    rank = 384
    outside = vectors[:, :, rank:]
    basis = vectors[:, :, :rank].clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        basis -= outside @ (outside.mT @ basis)
        basis = cqr384_warp_owned(
            basis, passes=2, ridge=1.0e-4, final_ridge=1.0e-7
        )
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
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def profile_ranknear(tri, vectors, values):
    marks = [event() for _ in range(7)]
    marks[0].record()
    rank = 256
    outside = vectors[:, :, rank:]
    basis = torch.empty(
        (vectors.shape[0], 1024, rank), device=vectors.device
    )
    sub._e095_rademacher128_kernel[(triton.cdiv(basis.numel(), 256),)](
        basis,
        total=basis.numel(),
        num_warps=8,
        num_stages=1,
    )
    marks[1].record()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for cycle in range(2):
        basis -= outside @ (outside.mT @ basis)
        marks[2 + cycle * 2].record()
        basis = sub._e084_cholesky_orthonormalize256(
            basis,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-7,
            gram_precision="highest",
        )
        marks[3 + cycle * 2].record()
    local_values = (basis * (tri @ basis)).sum(1)
    local_values, order = local_values.sort(1)
    basis = basis.gather(2, order[:, None, :].expand(-1, 1024, -1))
    output_q = vectors.clone()
    output_l = values.clone()
    output_q[:, :, :rank] = basis
    output_l[:, :rank] = local_values
    torch.set_float32_matmul_precision(previous)
    marks[6].record()
    marks[6].synchronize()
    names = (
        "seed",
        "projection0",
        "cqr256x2_0",
        "projection1",
        "cqr256x2_1",
        "rayleigh_sort_scatter",
    )
    phases = {
        name: marks[index].elapsed_time(marks[index + 1])
        for index, name in enumerate(names)
    }
    phases["complete"] = marks[0].elapsed_time(marks[-1])
    return (output_q, output_l), phases


@torch.no_grad()
def profile_psd(tri, vectors, values, candidate: bool):
    marks = [event() for _ in range(5)]
    marks[0].record()
    rank = 384
    outside = vectors[:, :, rank:]
    basis = vectors[:, :, :rank].clone()
    marks[1].record()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    basis -= outside @ (outside.mT @ basis)
    marks[2].record()
    if candidate:
        basis = cqr384_warp_owned(
            basis, passes=2, ridge=1.0e-4, final_ridge=1.0e-7
        )
    else:
        basis = sub.cholesky_orthonormalize(
            basis,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-7,
            inverse_precision="highest",
            gram_precision="highest",
        )
    marks[3].record()
    local_values = (basis * (tri @ basis)).sum(1)
    local_values, order = local_values.sort(1)
    basis = basis.gather(2, order[:, None, :].expand(-1, 1024, -1))
    output_q = vectors.clone()
    output_l = values.clone()
    output_q[:, :, :rank] = basis
    output_l[:, :rank] = local_values
    torch.set_float32_matmul_precision(previous)
    marks[4].record()
    marks[4].synchronize()
    phases = {
        "basis_clone": marks[0].elapsed_time(marks[1]),
        "projection": marks[1].elapsed_time(marks[2]),
        "cqr384x2": marks[2].elapsed_time(marks[3]),
        "rayleigh_sort_scatter": marks[3].elapsed_time(marks[4]),
        "complete": marks[0].elapsed_time(marks[4]),
    }
    return (output_q, output_l), phases


def elapsed(function):
    clear_l2_cache()
    begin = event()
    end = event()
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(a, b, pairs):
    for _ in range(3):
        a()
        b()
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("baseline", a), ("candidate", b))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["candidate"] - local["baseline"])
    baseline = statistics.median(samples["baseline"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
    }


def phase_medians(function, repeats=15):
    for _ in range(2):
        function()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        _, phases = function()
        samples.append(phases)
    return {
        "medians_ms": {
            key: statistics.median(row[key] for row in samples)
            for key in samples[0]
        },
        "samples_ms": samples,
    }


def scaled_orthogonality(vectors):
    n = vectors.shape[-2]
    identity = torch.eye(vectors.shape[-1], device=vectors.device)
    residual = (vectors.mT @ vectors - identity).abs().sum(dim=1).amax(dim=1)
    return residual / (torch.finfo(torch.float32).eps * n)


def gap_record(values, rank):
    gaps = values[:, 1:] - values[:, :-1]
    scale = values.abs().amax(dim=1).clamp_min(1.0e-30)
    normalized = gaps / scale[:, None]
    prefix = normalized[:, : rank - 1]
    boundary = normalized[:, rank - 1]
    return {
        "rank": rank,
        "minimum_all": float(normalized.amin()),
        "minimum_prefix": float(prefix.amin()),
        "boundary_min": float(boundary.amin()),
        "boundary_max": float(boundary.amax()),
        "counts_le_1e-4": [int(x) for x in (normalized <= 1e-4).sum(1)],
        "counts_le_1e-6": [int(x) for x in (normalized <= 1e-6).sum(1)],
        "counts_le_1e-8": [int(x) for x in (normalized <= 1e-8).sum(1)],
        "prefix_counts_le_1e-6": [
            int(x) for x in (prefix <= 1e-6).sum(1)
        ],
    }


@torch.no_grad()
def owned31_candidate(matrix, ranknear, psd):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tri, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tri, steps=42)
    repaired_q = vectors.clone()
    repaired_l = values.clone()
    if bool(ranknear.any()):
        q, l = repair_ranknear(
            tri[ranknear].contiguous(),
            vectors[ranknear].contiguous(),
            values[ranknear].contiguous(),
            2,
            2,
        )
        repaired_q[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = repair_psd_candidate(
            tri[psd].contiguous(),
            vectors[psd].contiguous(),
            values[psd].contiguous(),
        )
        repaired_q[psd], repaired_l[psd] = q, l
    vectors = complete_replay(repaired_q, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    # Final Newton is byte-for-byte the E444 schedule.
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


@torch.no_grad()
def full_exact35_candidate(
    exact35, local_clustered, local_ranknear, local_psd
):
    ordinary = ~local_clustered
    oq, ol = owned31_candidate(
        exact35[ordinary].contiguous(),
        local_ranknear[ordinary],
        local_psd[ordinary],
    )
    cq, cl = clustered1024(
        exact35[local_clustered].contiguous(),
        purification_steps=1,
        cqr_passes=1,
    )
    q = torch.empty_like(exact35)
    l = torch.empty(exact35.shape[:-1], device=exact35.device)
    q[ordinary], l[ordinary] = oq, ol
    q[local_clustered], l[local_clustered] = cq, cl
    return q, l


@torch.no_grad()
def main():
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    seed = benchmark_input_seed(SEED)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    dense, repeated, clustered, exact, ranknear, psd = masks(data)
    exact35_mask = ~(dense | repeated)
    exact35 = data[exact35_mask].contiguous()
    local_clustered = clustered[exact35_mask]
    local_ranknear = ranknear[exact35_mask]
    local_psd = psd[exact35_mask]
    exact31 = exact35[~local_clustered].contiguous()
    labels31 = labels[exact]
    ranknear31 = ranknear[exact]
    psd31 = psd[exact]

    band, _ = sub.dense_to_band32(
        exact31, precision="tf32x3", save_panels=False
    )
    tri, _ = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tri, steps=42)
    tri_rn = tri[ranknear31].contiguous()
    q_rn = vectors[ranknear31].contiguous()
    l_rn = values[ranknear31].contiguous()
    tri_psd = tri[psd31].contiguous()
    q_psd = vectors[psd31].contiguous()
    l_psd = values[psd31].contiguous()

    ranknear_profile = phase_medians(
        lambda: profile_ranknear(tri_rn, q_rn, l_rn)
    )
    psd_profile = phase_medians(
        lambda: profile_psd(tri_psd, q_psd, l_psd, False)
    )
    candidate_profile = phase_medians(
        lambda: profile_psd(tri_psd, q_psd, l_psd, True)
    )
    isolated = paired(
        lambda: repair_prefix(tri_psd, q_psd, l_psd, 384, 1, 2),
        lambda: repair_psd_candidate(tri_psd, q_psd, l_psd),
        24,
    )

    raw_orth = scaled_orthogonality(vectors)
    repaired_q = vectors.clone()
    repaired_l = values.clone()
    rn_output = repair_ranknear(tri_rn, q_rn, l_rn, 2, 2)
    psd_baseline = repair_prefix(tri_psd, q_psd, l_psd, 384, 1, 2)
    psd_candidate = repair_psd_candidate(tri_psd, q_psd, l_psd)
    repaired_q[ranknear31], repaired_l[ranknear31] = rn_output
    repaired_q[psd31], repaired_l[psd31] = psd_baseline
    repaired_orth = scaled_orthogonality(repaired_q)
    candidate_psd_orth = scaled_orthogonality(psd_candidate[0])

    full_candidate = full_exact35_candidate(
        exact35, local_clustered, local_ranknear, local_psd
    )
    full_check = check_implementation(exact35, full_candidate)
    final31_candidate = (
        full_candidate[0][~local_clustered],
        full_candidate[1][~local_clustered],
    )
    final_orth = scaled_orthogonality(final31_candidate[0])

    numerical = {
        "gap_distribution": {
            "rankdef_nearrank": gap_record(l_rn, 256),
            "psd": gap_record(l_psd, 384),
        },
        "orthogonality_scaled": {},
        "psd_candidate_difference": {
            "q_max_abs": float(
                (psd_candidate[0] - psd_baseline[0]).abs().amax()
            ),
            "l_max_abs": float(
                (psd_candidate[1] - psd_baseline[1]).abs().amax()
            ),
            "candidate_leaf_orth_max": float(candidate_psd_orth.amax()),
        },
        "complete_exact35_checker": full_check,
    }
    for index, name in enumerate(ref._MIXED_PROFILES):
        selected = labels31 == index
        if bool(selected.any()):
            numerical["orthogonality_scaled"][name] = {
                "raw_leaf42_max": float(raw_orth[selected].amax()),
                "after_baseline_leaf_repair_max": float(
                    repaired_orth[selected].amax()
                ),
                "after_candidate_final_newton_max": float(
                    final_orth[selected].amax()
                ),
            }

    projected_parent_ms = AUDITED_OWNED_PARENT_MS - isolated["saving_ms"]
    projected_parent_improvement = (
        isolated["saving_ms"] / AUDITED_OWNED_PARENT_MS
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": SEED, "actual": seed},
        "counts": {
            "owned_exact31": int(exact31.shape[0]),
            "rankdef_nearrank": int(ranknear31.sum()),
            "psd": int(psd31.sum()),
        },
        "baseline_attribution": {
            "rankdef_nearrank_repair": ranknear_profile,
            "psd_repair": psd_profile,
            "combined_complete_median_ms": (
                ranknear_profile["medians_ms"]["complete"]
                + psd_profile["medians_ms"]["complete"]
            ),
        },
        "candidate": {
            "description": (
                "FP32 warp-owned CUDA panel TRSM384 for both PSD CQR passes; "
                "projection, POTRF, CQR count, and final Newton unchanged"
            ),
            "phase_profile": candidate_profile,
            "isolated_psd_repair": isolated,
            "projected_owned_parent_ms": projected_parent_ms,
            "projected_owned_parent_improvement_fraction": (
                projected_parent_improvement
            ),
            "projected_gap_to_49ms_ms": projected_parent_ms - PARENT_BUDGET_MS,
        },
        "numerical": numerical,
        "submission_modified": False,
    }
    gate = (
        isolated["improvement_fraction"] >= 0.20
        and isolated["paired_delta_median_ms"] < 0.0
        and isolated["faster_pairs"] >= 16
        and full_check[0]
        and projected_parent_improvement >= 0.03
    )
    result["decision"] = (
        "continue: isolated, complete correctness, and parent gates pass"
        if gate
        else "close: leaf-repair candidate misses required gates"
    )
    print("ranknear", ranknear_profile["medians_ms"], flush=True)
    print("psd", psd_profile["medians_ms"], flush=True)
    print("candidate_profile", candidate_profile["medians_ms"], flush=True)
    print("isolated", isolated, flush=True)
    print("numerical", numerical, flush=True)
    print("decision", result["decision"], flush=True)
    path = ROOT / "results" / "band32_leaf_repair_b200.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
