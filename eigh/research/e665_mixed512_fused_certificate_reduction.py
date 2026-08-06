"""Fuse low-rank outer-certificate reductions without changing A@Q or repair.

The candidate preserves the selected columns, GEMM products, score thresholds,
per-row decision, and exact fallback.  It replaces only the pointwise/reduce
materializations after the A@Q and selected Gram GEMMs with two Triton kernels.
Production source is never edited.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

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


EXPECTED_HASH = (
    "e36a4fafb0f4920d1101f9b76b06a7835a5d5d06f683aae2536933a7aab52949"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e668_mixed512_fused_certificate_reduction.json"
DECLARED_SEED = 770001
DATASETS = (
    ("actual", None),
    ("rotation17", 17),
    ("rotation5907", 5907),
    ("rotation99173", 99173),
    ("rotation20260703", 20260703),
    ("catastrophic_seed1", 1),
    ("catastrophic_seed65536", 65536),
)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
PARENT_GATE_MS = 0.30
N = 512
SELECTED_COUNT = 88
ORIGINAL_CERT = sub._certify_eigh_output
TARGET_WINDOWS = (
    (1, 4, -8, 8),
    (7, 16, -4, 4),
    (5, 8, -8, 8),
    (13, 16, -4, 4),
    (1, 1, -40, 0),
)
DECISION_SINK: list[torch.Tensor] = []
RECORD_DECISION = False


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment_audit() -> dict:
    require_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU3_UUID:
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3:
            continue
        process_uuid = fields[1].removeprefix("GPU-")
        if process_uuid == uuid and int(fields[0]) != os.getpid():
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign process on GPU3: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


@triton.jit
def _certificate_partial_reduction_kernel(
    data,
    selected_vectors,
    selected_values,
    products,
    gram,
    values,
    workspace,
    selected_count: tl.constexpr,
    n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < n
    rows = tl.arange(0, n)

    data_tile = tl.load(
        data + batch * n * n + rows[:, None] * n + columns[None, :],
        mask=column_mask[None, :],
        other=0.0,
    )
    matrix_l1 = tl.sum(tl.abs(data_tile), axis=0)

    selected_mask = columns < selected_count
    product_tile = tl.load(
        products
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    vector_tile = tl.load(
        selected_vectors
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :],
        mask=selected_mask[None, :],
        other=0.0,
    )
    local_values = tl.load(
        selected_values + batch * selected_count + columns,
        mask=selected_mask,
        other=0.0,
    )
    residual_l1 = tl.sum(
        tl.abs(product_tile - vector_tile * local_values[None, :]),
        axis=0,
    )

    gram_rows = tl.arange(0, 128)
    gram_values = tl.load(
        gram
        + batch * selected_count * selected_count
        + gram_rows[:, None] * selected_count
        + columns[None, :],
        mask=(gram_rows[:, None] < selected_count)
        & selected_mask[None, :],
        other=0.0,
    )
    gram_values -= tl.where(
        (gram_rows[:, None] == columns[None, :])
        & selected_mask[None, :],
        1.0,
        0.0,
    )
    orthogonality_l1 = tl.sum(tl.abs(gram_values), axis=0)

    left = tl.load(
        values + batch * n + columns,
        mask=column_mask,
        other=-float("inf"),
    )
    right = tl.load(
        values + batch * n + columns + 1,
        mask=(columns + 1) < n,
        other=float("inf"),
    )
    ordering_error = left - right

    base = batch * 4 * n + columns
    tl.store(workspace + base, matrix_l1, mask=column_mask)
    tl.store(workspace + base + n, residual_l1, mask=column_mask)
    tl.store(workspace + base + 2 * n, orthogonality_l1, mask=column_mask)
    tl.store(workspace + base + 3 * n, ordering_error, mask=column_mask)


@triton.jit
def _certificate_final_reduction_kernel(
    workspace,
    values,
    safe,
    scores,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
    n: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    base = batch * 4 * n + columns
    matrix_scale = tl.max(tl.load(workspace + base), axis=0)
    matrix_scale = tl.maximum(matrix_scale, 1.0e-30)
    eigen_residual = tl.max(tl.load(workspace + base + n), axis=0)
    orthogonality_score = tl.max(
        tl.load(workspace + base + 2 * n), axis=0
    )
    ordering_error = tl.max(tl.load(workspace + base + 3 * n), axis=0)
    value_scale = tl.max(
        tl.abs(tl.load(values + batch * n + columns)), axis=0
    )
    value_scale = tl.maximum(value_scale, 1.0)
    eigen_score = eigen_residual / matrix_scale
    ordering_score = ordering_error / value_scale
    decision = (
        (eigen_score <= eigen_limit)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= ordering_limit)
        & (eigen_score == eigen_score)
        & (orthogonality_score == orthogonality_score)
        & (ordering_score == ordering_score)
        & (tl.abs(eigen_score) < float("inf"))
        & (tl.abs(orthogonality_score) < float("inf"))
        & (tl.abs(ordering_score) < float("inf"))
    )
    tl.store(safe + batch, decision)
    score_base = batch * 4
    tl.store(scores + score_base, eigen_score)
    tl.store(scores + score_base + 1, orthogonality_score)
    tl.store(scores + score_base + 2, ordering_score)
    tl.store(scores + score_base + 3, matrix_scale)


@torch.no_grad()
def fused_decision(
    data: torch.Tensor,
    selected_vectors: torch.Tensor,
    selected_values: torch.Tensor,
    products: torch.Tensor,
    gram: torch.Tensor,
    values: torch.Tensor,
    *,
    eigen_margin: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = data.shape[0]
    workspace = torch.empty(
        (batch, 4, N), device=data.device, dtype=torch.float32
    )
    safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
    scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
    _certificate_partial_reduction_kernel[(batch, triton.cdiv(N, 8))](
        data,
        selected_vectors,
        selected_values,
        products,
        gram,
        values,
        workspace,
        selected_count=SELECTED_COUNT,
        n=N,
        block_cols=8,
        num_warps=8,
        num_stages=1,
    )
    eps = torch.finfo(torch.float32).eps
    _certificate_final_reduction_kernel[(batch,)](
        workspace,
        values,
        safe,
        scores,
        eigen_limit=eigen_margin * 200.0 * float(N) * eps,
        ordering_limit=0.975 * 100.0 * float(N) * eps,
        n=N,
        num_warps=8,
        num_stages=1,
    )
    return safe, scores


def supported_call(
    data,
    windows,
    adaptive_gap_count,
    eigen_margin,
    residual_probe_count,
    residual_probe_threshold,
    matrix_scale,
) -> bool:
    return bool(
        data.shape[-1] == N
        and windows == TARGET_WINDOWS
        and adaptive_gap_count == 0
        and eigen_margin == 0.90
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is None
    )


@torch.no_grad()
def candidate_cert(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows=(),
    *,
    adaptive_gap_count: int = 0,
    eigen_margin: float = 0.975,
    residual_probe_count: int = 0,
    residual_probe_threshold: float = 0.0,
    matrix_scale: torch.Tensor | None = None,
):
    global DECISION_SINK
    if not supported_call(
        data,
        windows,
        adaptive_gap_count,
        eigen_margin,
        residual_probe_count,
        residual_probe_threshold,
        matrix_scale,
    ):
        return ORIGINAL_CERT(
            data,
            vectors,
            values,
            windows,
            adaptive_gap_count=adaptive_gap_count,
            eigen_margin=eigen_margin,
            residual_probe_count=residual_probe_count,
            residual_probe_threshold=residual_probe_threshold,
            matrix_scale=matrix_scale,
        )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * N // denominator
            chunks.append(
                torch.arange(
                    max(0, center + left),
                    min(N, center + right),
                    device=data.device,
                )
            )
        indices = torch.cat(chunks)
        selected_vectors = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        safe, _ = fused_decision(
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            eigen_margin=eigen_margin,
        )
        if RECORD_DECISION:
            DECISION_SINK.append(safe.detach().clone())
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@torch.no_grad()
def baseline_decision(data, vectors, values, windows, eigen_margin):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * N // denominator
            chunks.append(
                torch.arange(
                    max(0, center + left),
                    min(N, center + right),
                    device=data.device,
                )
            )
        indices = torch.cat(chunks)
        selected_vectors = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        residual = data @ selected_vectors - selected_vectors * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        eye = torch.eye(SELECTED_COUNT, device=data.device)
        orthogonality_score = (
            selected_vectors.mT @ selected_vectors - eye
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= eigen_margin * 200.0 * float(N) * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * float(N) * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
        return safe
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(candidate: bool):
    sub._certify_eigh_output = candidate_cert if candidate else ORIGINAL_CERT
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL_CERT


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(name: str, global_seed: int | None):
    declared = (
        DECLARED_SEED
        if global_seed is None
        else _combine(DECLARED_SEED, global_seed)
    )
    return (
        generate_input(
            640,
            N,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@torch.no_grad()
def capture_baseline(matrix: torch.Tensor):
    captured = []

    def wrapper(data, vectors, values, windows=(), **kwargs):
        if supported_call(
            data,
            windows,
            kwargs.get("adaptive_gap_count", 0),
            kwargs.get("eigen_margin", 0.975),
            kwargs.get("residual_probe_count", 0),
            kwargs.get("residual_probe_threshold", 0.0),
            kwargs.get("matrix_scale"),
        ):
            safe = baseline_decision(
                data, vectors, values, windows, kwargs["eigen_margin"]
            )
            captured.append((safe, (data, vectors, values, windows, kwargs)))
        return ORIGINAL_CERT(data, vectors, values, windows, **kwargs)

    sub._certify_eigh_output = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._certify_eigh_output = ORIGINAL_CERT
    if len(captured) != 1:
        raise RuntimeError(f"expected one target certificate, got {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def candidate_with_decision(matrix: torch.Tensor):
    global RECORD_DECISION
    DECISION_SINK.clear()
    RECORD_DECISION = True
    try:
        output = parent(matrix, True)
        torch.cuda.synchronize()
    finally:
        RECORD_DECISION = False
    if len(DECISION_SINK) != 1:
        raise RuntimeError(f"expected one fused decision, got {len(DECISION_SINK)}")
    safe = DECISION_SINK.pop()
    return output, safe


def timed_once(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - begin) * 1000.0
    del output
    return elapsed


@torch.no_grad()
def alternating_pairs(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} candidate={row['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
        require_hash(f"{label}_{pair_index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_median = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_median,
        "paired_improvement_fraction": paired_median / production_median,
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def check_output(matrix, output):
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": checker, "all_finite": finite}


def traffic_ledger(batch: int) -> dict:
    fp32 = 4
    baseline_residual_bytes = batch * N * SELECTED_COUNT * fp32
    baseline_data_abs_bytes = batch * N * N * fp32
    candidate_workspace_bytes = batch * 4 * N * fp32
    return {
        "selected_count": SELECTED_COUNT,
        "aq_gemm_preserved": True,
        "selected_gram_gemm_preserved": True,
        "baseline_residual_materialization_bytes": baseline_residual_bytes,
        "baseline_data_abs_materialization_bytes": baseline_data_abs_bytes,
        "candidate_workspace_bytes": candidate_workspace_bytes,
        "materialization_bytes_removed_lower_bound": (
            baseline_residual_bytes
            + baseline_data_abs_bytes
            - candidate_workspace_bytes
        ),
        "repair_decision_and_exact_fallback_preserved": True,
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    rows = []
    actual_matrix = None
    actual_cert_args = None
    strict_all = True
    for name, global_seed in DATASETS:
        matrix, declared = matrix_for(name, global_seed)
        production_output, (baseline_safe, cert_args) = capture_baseline(matrix)
        candidate_output, candidate_safe = candidate_with_decision(matrix)
        production_check = check_output(matrix, production_output)
        candidate_check = check_output(matrix, candidate_output)
        parity = bool(torch.equal(baseline_safe, candidate_safe))
        bitwise = bool(
            torch.equal(production_output[0], candidate_output[0])
            and torch.equal(production_output[1], candidate_output[1])
        )
        row = {
            "name": name,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": int(baseline_safe.numel()),
            "production_repair_indices": [
                int(item)
                for item in torch.nonzero(~baseline_safe)[:, 0].cpu().tolist()
            ],
            "candidate_repair_indices": [
                int(item)
                for item in torch.nonzero(~candidate_safe)[:, 0].cpu().tolist()
            ],
            "repair_decision_parity": parity,
            "parent_output_bitwise_equal": bitwise,
            "production_check": production_check,
            "candidate_check": candidate_check,
        }
        row["passed"] = bool(
            parity
            and bitwise
            and production_check["checker"][0]
            and production_check["all_finite"]
            and candidate_check["checker"][0]
            and candidate_check["all_finite"]
        )
        strict_all &= row["passed"]
        rows.append(row)
        print(
            f"dataset={name} lowrank={row['lowrank_count']} "
            f"repairs={row['production_repair_indices']} parity={parity} "
            f"bitwise={bitwise} strict={row['passed']}",
            flush=True,
        )
        if name == "actual":
            actual_matrix = matrix
            actual_cert_args = cert_args
        else:
            del matrix
        del production_output, candidate_output
        require_hash(name)
        if not row["passed"]:
            break

    stage_timing = None
    parent_timing = None
    if strict_all and len(rows) == len(DATASETS):
        data, vectors, values, windows, kwargs = actual_cert_args
        stage_timing = alternating_pairs(
            lambda: ORIGINAL_CERT(data, vectors, values, windows, **kwargs),
            lambda: candidate_cert(data, vectors, values, windows, **kwargs),
            STAGE_PAIRS,
            "stage",
        )
        parent_timing = alternating_pairs(
            lambda: parent(actual_matrix, False),
            lambda: parent(actual_matrix, True),
            PARENT_PAIRS,
            "parent",
        )

    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
    )
    decision = (
        "GO"
        if strict_all and len(rows) == len(DATASETS) and parent_gate
        else (
            "REJECT_DECISION_OR_STRICT_PARITY"
            if not strict_all or len(rows) != len(DATASETS)
            else "NO_GO_PARENT_BELOW_0.3MS"
        )
    )
    require_hash("finish")
    result = {
        "experiment": "E668_mixed512_fused_certificate_reduction",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_audit(),
        "scope": {
            "target": (
                "_e212_mixed_lowrank512 outer _certify_eigh_output called "
                "from _mixed512_eigh_scheduled lowrank slice"
            ),
            "certificate_not_deleted_or_skipped": True,
            "aq_and_gram_gemms_unchanged": True,
            "fused_only": (
                "residual, matrix-scale, Gram postprocessing, ordering reductions"
            ),
            "upstream_rayleigh_reuse_rejected": (
                "positive384 Rayleigh omits cross null/positive residual that "
                "caused catastrophic seeds; reassociation cannot preserve decision"
            ),
        },
        "traffic_actual": traffic_ledger(rows[0]["lowrank_count"]),
        "decision_parity_rows": rows,
        "strict_all": strict_all and len(rows) == len(DATASETS),
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "parent_gate": {
            "required_paired_saving_ms": PARENT_GATE_MS,
            "passed": parent_gate,
        },
        "decision": decision,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
