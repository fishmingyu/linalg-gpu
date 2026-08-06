"""B200 fixed-shape fusion audit for E562's second-CQR Newton steps."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "1e74590132214c65ea77f12877abc90bb7f82a85ea92b8a73833166b9b2f69a8"
RESULT_PATH = ROOT / "results/bw479_e562_newton_fusion.json"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_OFFSETS = (1, 7, 17, 41, 97, 211, 509, 1009, 4093, 8191, 16381, 32749)
MODES = ("fused_affine", "baddbmm")
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_CANDIDATE = sub.nearrank1024_qr_candidate
ORIGINAL_CERTIFICATE = sub._certify_eigh_output


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def matrix_for(declared):
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@triton.jit
def affine_gram_kernel(gram, total, rank: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < total
    local = offsets % (rank * rank)
    row = local // rank
    column = local - row * rank
    value = tl.load(gram + offsets, mask=valid, other=0.0)
    value = -0.5 * value + tl.where(row == column, 1.5, 0.0)
    tl.store(gram + offsets, value, mask=valid)


def affine_gram_(gram):
    total = gram.numel()
    affine_gram_kernel[(triton.cdiv(total, 1024),)](
        gram,
        total,
        rank=256,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return gram


@torch.no_grad()
def two_newton(null, mode):
    result = null
    for _ in range(2):
        gram = result.mT @ result
        if mode == "production":
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        elif mode == "fused_affine":
            affine_gram_(gram)
            result = result @ gram
        elif mode == "baddbmm":
            result = torch.baddbmm(
                result, result, gram, beta=1.5, alpha=-0.5
            )
        else:
            raise ValueError(mode)
    return result


@torch.no_grad()
def candidate_impl(
    matrix: torch.Tensor,
    *,
    mode: str,
    qr_module=None,
    split_fn=None,
    cholesky_fn=None,
    compact_wy_fn=None,
    low_precision_projector: bool = False,
    low_precision_sign: bool = False,
):
    if cholesky_fn is None:
        cholesky_fn = sub.cholesky_orthonormalize
    if compact_wy_fn is None:
        compact_wy_fn = sub.compact_wy_orthogonalize_1024x384
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch, n, _ = matrix.shape
    nullity, positive_rank = n // 4, 3 * n // 4
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)

    ratio = 10.0 ** (1.0 / (positive_rank - 1))
    trace_constant = 0.1 * (ratio**positive_rank - 1.0) / (ratio - 1.0)
    upper = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = eye - matrix / upper[:, None, None]
    if low_precision_projector:
        projector = projector.to(torch.float16)
        for _ in range(6):
            projector = torch.bmm(projector, projector)
        projector = projector.to(torch.float32)
    else:
        for _ in range(6):
            projector = projector @ projector
    projector = 0.5 * (projector + projector.mT)

    null = cholesky_fn(
        projector[:, :, :nullity].clone(), passes=1, ridge=1e-6
    )
    null = projector @ null
    null = two_newton(null, mode)

    qr_seed = torch.empty((batch, n, 384), device=matrix.device)
    qr_seed[:, :, :nullity] = null
    qr_seed[:, :, nullity:] = eye[:, :, nullity:384]
    full_basis = compact_wy_fn(
        qr_module, qr_seed, complete=True, newton_steps=0
    )
    null = full_basis[:, :, :nullity]
    positive = full_basis[:, :, nullity:]
    projected = positive.mT @ matrix @ positive
    rotation, positive_values = sub.nearrank_positive768_candidate(
        projected,
        split_fn=split_fn,
        low_precision_sign=low_precision_sign,
    )
    vectors = torch.cat((null, positive @ rotation), dim=-1)
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values = torch.cat(
        (
            torch.zeros((batch, nullity), device=matrix.device),
            positive_values,
        ),
        dim=-1,
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def make_candidate(mode):
    def candidate(matrix, **kwargs):
        return candidate_impl(matrix, mode=mode, **kwargs)

    return candidate


CANDIDATES = {mode: make_candidate(mode) for mode in MODES}


@contextlib.contextmanager
def patched(mode):
    sub.nearrank1024_qr_candidate = (
        ORIGINAL_CANDIDATE if mode == "production" else CANDIDATES[mode]
    )
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL_CANDIDATE


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def raw(data, mode):
    with patched(mode):
        return sub._nearrank1024_eigh(
            data,
            low_precision_projector=False,
            low_precision_sign=True,
        )


@torch.no_grad()
def make_second_cqr_input(matrix):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch, n, _ = matrix.shape
    nullity, positive_rank = n // 4, 3 * n // 4
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    ratio = 10.0 ** (1.0 / (positive_rank - 1))
    trace_constant = 0.1 * (ratio**positive_rank - 1.0) / (ratio - 1.0)
    upper = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = eye - matrix / upper[:, None, None]
    for _ in range(6):
        projector = projector @ projector
    projector = 0.5 * (projector + projector.mT)
    null = sub.cholesky_orthonormalize(
        projector[:, :, :nullity].clone(), passes=1, ridge=1e-6
    )
    null = projector @ null
    torch.set_float32_matmul_precision(previous)
    return null


@torch.no_grad()
def phase_profile(null, repeats=16):
    rows = []
    for _ in range(2):
        two_newton(null, "production")
    torch.cuda.synchronize()
    for _ in range(repeats):
        clear_l2_cache()
        events = [torch.cuda.Event(True) for _ in range(7)]
        events[0].record()
        first_gram = null.mT @ null
        events[1].record()
        first_gram.mul_(-0.5)
        first_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        events[2].record()
        first = null @ first_gram
        events[3].record()
        second_gram = first.mT @ first
        events[4].record()
        second_gram.mul_(-0.5)
        second_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        events[5].record()
        second = first @ second_gram
        events[6].record()
        events[-1].synchronize()
        rows.append(
            {
                "gram1_ms": events[0].elapsed_time(events[1]),
                "affine1_ms": events[1].elapsed_time(events[2]),
                "null_gram1_ms": events[2].elapsed_time(events[3]),
                "gram2_ms": events[3].elapsed_time(events[4]),
                "affine2_ms": events[4].elapsed_time(events[5]),
                "null_gram2_ms": events[5].elapsed_time(events[6]),
                "total_ms": events[0].elapsed_time(events[6]),
            }
        )
        del first_gram, first, second_gram, second
    return {
        "shape": list(null.shape),
        "samples": rows,
        "medians_ms": {
            key: statistics.median(row[key] for row in rows)
            for key in rows[0]
        },
    }


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def strict_pairs(production, candidate, pairs, label):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    savings = []
    orders = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        orders.append(",".join(name for name, _ in order))
        for name, function in order:
            local[name] = timed_once(function)
        production_samples.append(local["production"])
        candidate_samples.append(local["candidate"])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} pair={index + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    production_median = statistics.median(production_samples)
    candidate_median = statistics.median(candidate_samples)
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "orders": orders,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "independent_reduction_fraction": 1.0 - candidate_median / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def traced_guarded(data, mode):
    original_eigh = torch.linalg.eigh
    original_certificate = sub._certify_eigh_output
    eigh_records = []
    certificate_records = []

    def eigh_wrapper(matrix, *args, **kwargs):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = original_eigh(matrix, *args, **kwargs)
        end.record()
        eigh_records.append((list(matrix.shape), begin, end))
        return result

    def certificate_wrapper(*args, **kwargs):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = original_certificate(*args, **kwargs)
        end.record()
        certificate_records.append((begin, end))
        return result

    torch.linalg.eigh = eigh_wrapper
    sub._certify_eigh_output = certificate_wrapper
    try:
        output = parent(data, mode)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
        sub._certify_eigh_output = original_certificate
    checked = check_implementation(data, output)
    del output
    eigh = [
        {"shape": shape, "elapsed_ms": begin.elapsed_time(end)}
        for shape, begin, end in eigh_records
    ]
    exact = [row for row in eigh if row["shape"][-2:] == [1024, 1024]]
    return {
        "checker": checked,
        "certificate_calls": len(certificate_records),
        "certificate_ms": sum(
            begin.elapsed_time(end) for begin, end in certificate_records
        ),
        "all_torch_linalg_eigh_calls": eigh,
        "n1024_exact_calls": exact,
        "repaired_rows": sum(row["shape"][0] for row in exact),
        "n1024_exact_ms": sum(row["elapsed_ms"] for row in exact),
        "full_batch_fallback_calls": sum(
            row["shape"][0] == data.shape[0] for row in exact
        ),
    }


def foreign_processes(uuid):
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory "
        "--format=csv,noheader,nounits",
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    return [
        line for line in completed.stdout.splitlines()
        if uuid in line and int(line.split(",", 1)[0]) != os.getpid()
    ]


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"GPU not exclusive: {foreign}")

    actual = matrix_for(DECLARED_SEED)
    null = make_second_cqr_input(actual)
    phase = phase_profile(null)
    stage_screens = {}
    actual_raw_checks = {}
    for mode in MODES:
        production_output = two_newton(null, "production")
        candidate_output = two_newton(null, mode)
        torch.cuda.synchronize()
        difference = {
            "max_abs": float(
                (production_output - candidate_output).abs().amax().item()
            ),
            "bitwise_equal": bool(
                torch.equal(production_output, candidate_output)
            ),
        }
        del production_output, candidate_output
        timing = strict_pairs(
            lambda: two_newton(null, "production"),
            lambda m=mode: two_newton(null, m),
            STAGE_PAIRS,
            f"stage/{mode}",
        )
        raw_output = raw(actual, mode)
        actual_raw_checks[mode] = check_implementation(actual, raw_output)
        del raw_output
        stage_screens[mode] = {
            "difference": difference,
            "timing": timing,
            "actual_raw_checker": actual_raw_checks[mode],
        }
        assert_hash(f"after_stage_{mode}")

    eligible = [
        mode for mode in MODES if actual_raw_checks[mode][0]
    ]
    selected = max(
        eligible,
        key=lambda mode: stage_screens[mode]["timing"]["paired_saving_median_ms"],
    ) if eligible else None
    result = {
        "experiment": "BW479_E562_newton_fusion",
        "submission_sha256_before": EXPECTED_HASH,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "phase_profile": phase,
        "prior_guard_profile": {
            "actual_certificate_ms_from_BW543": 0.5672640204429626,
            "guard_audit_cases": 17,
            "repaired_rows": 7,
            "total_rows": 1020,
            "repair_fraction": 7 / 1020,
            "repair_cost_source": "six subset n1024 system eigensolves; no full-batch fallback",
        },
        "candidate_scope": (
            "only second-CQR two-Newton Gram affine; GEMM order, final Newton, "
            "certificate thresholds, safe mask, and repair remain unchanged"
        ),
        "stage_screens": stage_screens,
        "selected_mode": selected,
        "parent_timing": None,
        "actual_guard_traces": None,
        "seed_guard_audit": [],
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if selected is None:
        result["decision"] = "REJECT_NO_SAFE_FUSION"
        result["submission_sha256_after"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["parent_timing"] = strict_pairs(
        lambda: parent(actual, "production"),
        lambda: parent(actual, selected),
        PARENT_PAIRS,
        "parent",
    )
    result["actual_guard_traces"] = {
        "production": traced_guarded(actual, "production"),
        "candidate": traced_guarded(actual, selected),
    }

    seed_specs = [
        ("rotation", global_seed, _combine(DECLARED_SEED, global_seed))
        for global_seed in ROTATIONS
    ]
    seed_specs.extend(
        ("extra", offset, DECLARED_SEED + offset)
        for offset in EXTRA_OFFSETS
    )
    for kind, key, declared in seed_specs:
        data = matrix_for(declared)
        production_trace = traced_guarded(data, "production")
        candidate_trace = traced_guarded(data, selected)
        row = {
            "kind": kind,
            "key": key,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "production_guard_trace": production_trace,
            "candidate_guard_trace": candidate_trace,
        }
        result["seed_guard_audit"].append(row)
        print(
            f"{kind}={key} prod_pass={production_trace['checker'][0]} "
            f"cand_pass={candidate_trace['checker'][0]} "
            f"prod_repair={production_trace['repaired_rows']} "
            f"cand_repair={candidate_trace['repaired_rows']}",
            flush=True,
        )
        del data
        assert_hash(f"seed_{kind}_{key}")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    traces = [result["actual_guard_traces"]] + [
        {
            "production": row["production_guard_trace"],
            "candidate": row["candidate_guard_trace"],
        }
        for row in result["seed_guard_audit"]
    ]
    all_pass = all(
        item["production"]["checker"][0]
        and item["candidate"]["checker"][0]
        for item in traces
    )
    no_full_fallback = all(
        item["candidate"]["full_batch_fallback_calls"] == 0
        for item in traces
    )
    repair_semantics_equal = all(
        item["production"]["repaired_rows"]
        == item["candidate"]["repaired_rows"]
        for item in traces
    )
    parent_gate = (
        result["parent_timing"]["paired_reduction_fraction"] >= 0.005
    )
    result["aggregate"] = {
        "cases": len(traces),
        "rotations": 4,
        "extras": len(EXTRA_OFFSETS),
        "all_guarded_pass": all_pass,
        "candidate_no_full_batch_fallback": no_full_fallback,
        "repair_row_counts_equal_to_production": repair_semantics_equal,
        "production_repaired_rows": sum(
            item["production"]["repaired_rows"] for item in traces
        ),
        "candidate_repaired_rows": sum(
            item["candidate"]["repaired_rows"] for item in traces
        ),
    }
    result["gate"] = {
        "parent_ge_half_percent": parent_gate,
        "actual_four_rotations_extras_all_pass": all_pass,
        "no_full_batch_fallback": no_full_fallback,
        "repair_semantics_equal": repair_semantics_equal,
        "passed": bool(
            parent_gate and all_pass and no_full_fallback and repair_semantics_equal
        ),
    }
    result["decision"] = (
        "PROMOTE_E562_FUSED_GRAM_AFFINE"
        if result["gate"]["passed"]
        else "REJECT_INSUFFICIENT_GAIN_OR_GUARD_DRIFT"
    )
    if not parent_gate:
        result["insufficient_gain_reason"] = (
            "The two Gram and two null@Gram GEMMs dominate the second-CQR "
            "Newton stage; fusing only the two affine pointwise kernels removes "
            "memory passes/launches but cannot materially reduce GEMM time."
        )
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    result["submission_modified"] = False
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "phase": phase["medians_ms"],
                "stage_screens": stage_screens,
                "selected": selected,
                "parent_timing": result["parent_timing"],
                "aggregate": result["aggregate"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
