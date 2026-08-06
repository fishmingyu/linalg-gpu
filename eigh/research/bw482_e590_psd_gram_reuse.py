"""Reuse E590's pre-Newton Gram as a conservative PSD guard certificate.

The pooled rank-320 solver already forms G=Q.T@Q for its final Newton step.
For E=G-I, the exact post-Newton Gram error is

    E' = -0.75 E^2 + 0.25 E^3.

Consequently ``0.75*||E||_1^2 + 0.25*||E||_1^3`` is a conservative bound.
Rows below a deliberately tighter bound skip the later redundant PSD Gram;
all uncertain rows retain the production highest-precision Gram guard and
the same conservative PSD repair.  No auxiliary stream is used.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = (
    "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
)
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
PARENT_PAIRS = 32
PRE_ERROR_THRESHOLD = 1.0e-2
BOUND_AT_THRESHOLD = (
    0.75 * PRE_ERROR_THRESHOLD**2 + 0.25 * PRE_ERROR_THRESHOLD**3
)
MIN_PARENT_SAVING_MS = 0.245
ORIGINAL_SCHEDULER = sub._mixed512_eigh_scheduled
LAST_PRE_ERROR = None


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@torch.no_grad()
def route_groups(data: torch.Tensor):
    _, stats = sub._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = torch.empty(
        (batch,), device=data.device, dtype=torch.int32
    )
    counts_device = torch.zeros(
        (9,), device=data.device, dtype=torch.int32
    )
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=sub.triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    return (
        [packed[starts[i] : starts[i + 1]] for i in range(9)],
        counts,
    )


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return statistics.median(samples), samples


def pre_error_from_gram(gram: torch.Tensor, dense_count: int):
    psd_gram = gram[dense_count:]
    diagonal = psd_gram.diagonal(dim1=-2, dim2=-1)
    row_l1 = (
        psd_gram.abs().sum(dim=1)
        - diagonal.abs()
        + (diagonal - 1.0).abs()
    )
    return row_l1.amax(dim=1)


@torch.no_grad()
def pooled_with_certificate(
    data: torch.Tensor,
    dense_count: int,
    *,
    hybrid_solver=None,
):
    del hybrid_solver
    global LAST_PRE_ERROR
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :320])
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        rotation, top_values = sub.owned_eigh_n320(projected)
        top = top @ rotation
        vectors, values = sub._e159_dense512_merge(
            top, tail, top_values
        )
        gram = vectors.mT @ vectors
        pre_error = pre_error_from_gram(gram, dense_count)
        LAST_PRE_ERROR = pre_error.detach()
        pre_safe = pre_error < PRE_ERROR_THRESHOLD
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        return vectors, values, pre_safe
    finally:
        torch.set_float32_matmul_precision(previous)


def candidate_scheduler_source() -> str:
    source = inspect.getsource(sub._mixed512_eigh_scheduled)
    source = source.replace(
        "def _mixed512_eigh_scheduled(\n",
        "def _bw482_mixed512_eigh_scheduled(\n",
        1,
    )
    old_call = '''        unified_vectors, unified_values = mixed_dense_fast(
            unified_input, hybrid_solver=hybrid_eigh_512
        )'''
    new_call = '''        unified_vectors, unified_values, psd_pre_safe = (
            _bw482_pooled_with_certificate(
                unified_input,
                dense_input.shape[0],
                hybrid_solver=hybrid_eigh_512,
            )
        )'''
    if source.count(old_call) != 1:
        raise RuntimeError("pooled solver call template changed")
    source = source.replace(old_call, new_call, 1)
    old_guard = '''        torch.set_float32_matmul_precision("highest")
        psd_gram = psd_output[0].mT @ psd_output[0]
        psd_gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        psd_risk = psd_gram.abs().sum(dim=1).amax(dim=1) > 5.0e-3
        torch.set_float32_matmul_precision(previous_precision)'''
    new_guard = '''        psd_risk = ~psd_pre_safe
        uncertain = torch.nonzero(psd_risk, as_tuple=False).flatten()
        if uncertain.numel():
            torch.set_float32_matmul_precision("highest")
            uncertain_vectors = psd_output[0].index_select(0, uncertain)
            psd_gram = uncertain_vectors.mT @ uncertain_vectors
            psd_gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            uncertain_risk = (
                psd_gram.abs().sum(dim=1).amax(dim=1) > 5.0e-3
            )
            psd_risk = torch.zeros_like(psd_pre_safe)
            psd_risk[uncertain] = uncertain_risk
            torch.set_float32_matmul_precision(previous_precision)'''
    if source.count(old_guard) != 1:
        raise RuntimeError("PSD guard template changed")
    return source.replace(old_guard, new_guard, 1)


sub._bw482_pooled_with_certificate = pooled_with_certificate
exec(candidate_scheduler_source(), sub.__dict__)
CANDIDATE_SCHEDULER = sub._bw482_mixed512_eigh_scheduled


@contextlib.contextmanager
def candidate_enabled(enabled: bool):
    sub._mixed512_eigh_scheduled = (
        CANDIDATE_SCHEDULER if enabled else ORIGINAL_SCHEDULER
    )
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL_SCHEDULER


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with candidate_enabled(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def final_psd_guard(vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = vectors.mT @ vectors
        gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        score = gram.abs().sum(dim=1).amax(dim=1)
        return score, score > 5.0e-3
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def band_guard(matrix: torch.Tensor, output):
    vectors, values = output
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        residual = (
            matrix @ vectors - vectors * values[:, None, :]
        ).abs().sum(dim=1).amax(dim=1)
        scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        score = residual / (
            torch.finfo(torch.float32).eps * 512 * scale
        )
        return score, score > 100.0
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def audit_seed(declared_seed: int):
    data = matrix_for(declared_seed)
    groups, counts = route_groups(data)
    (
        lowrank,
        unknown,
        spectrum,
        band,
        dense,
        repeated,
        clustered,
        psd,
        rowscale,
    ) = groups
    del lowrank, unknown, spectrum, repeated, clustered, rowscale
    unified = torch.cat((dense, psd), dim=0)
    production_vectors, production_values = sub.mixed_dense_fast(
        unified, hybrid_solver=sub.hybrid_eigh_512
    )
    candidate_vectors, candidate_values, pre_safe = (
        pooled_with_certificate(unified, dense.shape[0])
    )
    pre_error = LAST_PRE_ERROR.clone()
    psd_vectors = production_vectors[dense.shape[0] :]
    final_score, final_risk = final_psd_guard(psd_vectors)
    uncertain = ~pre_safe
    false_safe = pre_safe & final_risk
    return {
        "data": data,
        "groups": groups,
        "counts": counts,
        "dense_count": int(dense.shape[0]),
        "psd_count": int(psd.shape[0]),
        "band_count": int(band.shape[0]),
        "pooled_vectors_bitwise": bool(
            torch.equal(production_vectors, candidate_vectors)
        ),
        "pooled_values_bitwise": bool(
            torch.equal(production_values, candidate_values)
        ),
        "pre_error_min": float(pre_error.amin().item()),
        "pre_error_median": float(pre_error.median().item()),
        "pre_error_max": float(pre_error.amax().item()),
        "pre_safe_count": int(pre_safe.sum().item()),
        "uncertain_count": int(uncertain.sum().item()),
        "final_score_min": float(final_score.amin().item()),
        "final_score_median": float(final_score.median().item()),
        "final_score_max": float(final_score.amax().item()),
        "final_risk_count": int(final_risk.sum().item()),
        "false_safe_count": int(false_safe.sum().item()),
    }


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def strict_pairs(data: torch.Tensor):
    functions = {
        "production": lambda: parent(data, False),
        "candidate": lambda: parent(data, True),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair_index in range(PARENT_PAIRS):
        order = (
            ("production", "candidate")
            if pair_index % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            local[name] = timed_once(functions[name])
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"parent pair={pair_index + 1:02d}/{PARENT_PAIRS} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": PARENT_PAIRS,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA stream")
    props = torch.cuda.get_device_properties(device)

    actual_audit = audit_seed(DECLARED_SEED)
    data = actual_audit.pop("data")
    groups = actual_audit.pop("groups")
    (
        lowrank,
        unknown,
        spectrum,
        band,
        dense,
        repeated,
        clustered,
        psd,
        rowscale,
    ) = groups
    del lowrank, spectrum, repeated, clustered
    unified = torch.cat((dense, psd), dim=0)

    pooled_ms, pooled_samples = timed(
        lambda: sub.mixed_dense_fast(
            unified, hybrid_solver=sub.hybrid_eigh_512
        )
    )
    pooled_output = sub.mixed_dense_fast(
        unified, hybrid_solver=sub.hybrid_eigh_512
    )
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    pooled_basis = sub.normalize_columns_(
        unified @ unified[:, :, :320]
    )
    pooled_complete = sub.mixed_qr_active(
        pooled_basis.contiguous(), complete=True, module=None
    )
    pooled_top = pooled_complete[:, :, :320]
    pooled_projected = pooled_top.mT @ unified @ pooled_top
    rank320_ms, rank320_samples = timed(
        lambda: sub.owned_eigh_n320(pooled_projected)
    )
    torch.set_float32_matmul_precision(previous_precision)
    psd_vectors = pooled_output[0][dense.shape[0] :]
    guard_ms, guard_samples = timed(
        lambda: final_psd_guard(psd_vectors)
    )
    # The certificate reduction itself is measured against the already-live
    # pre-Newton Gram; its GEMM is owned by the production Newton step.
    pooled_with_certificate(unified, dense.shape[0])
    live_pre_error = LAST_PRE_ERROR
    certificate_ms, certificate_samples = timed(
        lambda: (
            live_pre_error < PRE_ERROR_THRESHOLD,
            0.75 * live_pre_error.square()
            + 0.25 * live_pre_error.square() * live_pre_error,
        )
    )

    empty = band[:0]
    band_ms, band_samples = timed(
        lambda: sub._mixed512_owned_exact_packed(empty, band, 0)[1]
    )
    band_output = sub._mixed512_owned_exact_packed(empty, band, 0)[1]
    band_guard_ms, band_guard_samples = timed(
        lambda: band_guard(band, band_output)
    )
    band_score, band_risk = band_guard(band, band_output)

    psd_score, psd_risk = final_psd_guard(psd_vectors)
    repair_ms = None
    repair_samples = None
    if bool(psd_risk.any().item()):
        repair_ms, repair_samples = timed(
            lambda: sub.mixed_psd_rowscale_fused(
                psd[psd_risk].contiguous(),
                rowscale[:0].contiguous(),
                qr_module=None,
            )
        )

    ledger = {
        "route_counts": {
            name: count
            for name, count in zip(
                (
                    "lowrank",
                    "unknown",
                    "spectrum",
                    "band",
                    "dense",
                    "repeated",
                    "clustered",
                    "psd",
                    "rowscale",
                ),
                actual_audit["counts"],
            )
        },
        "pooled_dense_psd": {
            "batch": int(unified.shape[0]),
            "median_ms": pooled_ms,
            "samples_ms": pooled_samples,
            "rank320_solve_median_ms": rank320_ms,
            "rank320_solve_samples_ms": rank320_samples,
        },
        "psd_final_gram_guard": {
            "batch": int(psd.shape[0]),
            "median_ms": guard_ms,
            "samples_ms": guard_samples,
            "risk_count": int(psd_risk.sum().item()),
            "score_min": float(psd_score.amin().item()),
            "score_median": float(psd_score.median().item()),
            "score_max": float(psd_score.amax().item()),
        },
        "pre_certificate_reduction": {
            "median_ms": certificate_ms,
            "samples_ms": certificate_samples,
            "threshold": PRE_ERROR_THRESHOLD,
            "post_newton_bound_at_threshold": BOUND_AT_THRESHOLD,
        },
        "psd_repair": {
            "median_ms": repair_ms,
            "samples_ms": repair_samples,
        },
        "exact_band": {
            "batch": int(band.shape[0]),
            "complete_median_ms": band_ms,
            "complete_samples_ms": band_samples,
            "guard_median_ms": band_guard_ms,
            "guard_samples_ms": band_guard_samples,
            "risk_count": int(band_risk.sum().item()),
            "score_min": float(band_score.amin().item()),
            "score_median": float(band_score.median().item()),
            "score_max": float(band_score.amax().item()),
        },
        "unknown_count": int(unknown.shape[0]),
    }
    print("LEDGER", json.dumps(ledger, indent=2), flush=True)
    print(
        "ACTUAL_RISK",
        json.dumps(actual_audit, indent=2),
        flush=True,
    )
    require_hash("after_ledger")

    theoretical_saving = guard_ms - certificate_ms
    if theoretical_saving < MIN_PARENT_SAVING_MS:
        print(
            f"CLOSE_AMDAHL theoretical_saving={theoretical_saving:.6f}",
            flush=True,
        )
        return

    seed_audits = [{"declared_seed": DECLARED_SEED, **actual_audit}]
    actual_checks = {
        "production": check_implementation(data, parent(data, False)),
        "candidate": check_implementation(data, parent(data, True)),
    }
    rotations = []
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        audit = audit_seed(declared)
        rotation_data = audit.pop("data")
        audit.pop("groups")
        checks = {
            "production": check_implementation(
                rotation_data, parent(rotation_data, False)
            ),
            "candidate": check_implementation(
                rotation_data, parent(rotation_data, True)
            ),
        }
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "risk_audit": audit,
            "checks": checks,
        }
        rotations.append(row)
        seed_audits.append({"declared_seed": declared, **audit})
        print("ROTATION", json.dumps(row, indent=2), flush=True)
        del rotation_data
        require_hash(f"rotation_{global_seed}")

    false_safe_total = sum(row["false_safe_count"] for row in seed_audits)
    if false_safe_total:
        print(
            f"CLOSE_CERTIFICATE false_safe_total={false_safe_total}",
            flush=True,
        )
        return
    if not (
        all(check[0] for check in actual_checks.values())
        and all(
            all(check[0] for check in row["checks"].values())
            for row in rotations
        )
    ):
        print("CLOSE_CORRECTNESS", flush=True)
        return

    parent_timing = strict_pairs(data)
    require_hash("finish")
    result = {
        "experiment": "BW482_E590_PSD_pre_Gram_certificate",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "logical_index": device,
            "physical_index": 2,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "ledger": ledger,
        "actual_risk": actual_audit,
        "actual_checks": actual_checks,
        "rotations": rotations,
        "parent_timing": parent_timing,
        "gate": {
            "theoretical_saving_ge_0p245_ms": (
                theoretical_saving >= MIN_PARENT_SAVING_MS
            ),
            "false_safe_total": false_safe_total,
            "actual_and_four_rotations_strict": True,
            "parent_ge_half_percent": (
                parent_timing["paired_reduction_fraction"] >= 0.005
            ),
        },
    }
    print("FINAL_RESULT_JSON")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
