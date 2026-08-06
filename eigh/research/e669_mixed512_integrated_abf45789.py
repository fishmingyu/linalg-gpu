"""Read-only integrated validation of the E668 mixed512 certificate."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval as eigh_eval
import submission as sub
from benchmarks.bench_eigh import BenchCase, _to_eval_case
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import set_seed


EXPECTED_HASH = (
    "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e669_mixed512_integrated_abf45789.json"
LOG = ROOT / "results/e669_mixed512_integrated_abf45789.log"
BASE_SEED = 770001
TARGET_WINDOWS = (
    (1, 4, -8, 8),
    (7, 16, -4, 4),
    (5, 8, -8, 8),
    (13, 16, -4, 4),
    (1, 1, -40, 0),
)
DATASETS = (
    ("actual", None),
    ("rotation17", 17),
    ("rotation5907", 5907),
    ("rotation99173", 99173),
    ("rotation20260703", 20260703),
    ("catastrophic_seed1", 1),
    ("catastrophic_seed65536", 65536),
)
ORIGINAL_HELPER = sub._e668_certify_mixed512_output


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
        raise RuntimeError(f"wrong physical GPU3 UUID: {uuid}")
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


def selected_inputs(data, vectors, values, windows):
    chunks = []
    for numerator, denominator, left, right in windows:
        center = numerator * 512 // denominator
        chunks.append(
            torch.arange(
                max(0, center + left),
                min(512, center + right),
                device=data.device,
            )
        )
    indices = torch.cat(chunks)
    return vectors.index_select(2, indices), values.index_select(1, indices)


@torch.no_grad()
def reference_decision(data, vectors, values, windows, eigen_margin):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        selected, selected_values = selected_inputs(data, vectors, values, windows)
        residual = data @ selected - selected * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        eye = torch.eye(selected_count, device=data.device)
        orthogonality_score = (
            selected.mT @ selected - eye
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
        eps = torch.finfo(torch.float32).eps
        return (
            (eigen_score <= eigen_margin * 200.0 * 512.0 * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * 512.0 * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def integrated_decision(data, vectors, values, windows, eigen_margin):
    batch = data.shape[0]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        selected, selected_values = selected_inputs(data, vectors, values, windows)
        products = data @ selected
        gram = selected.mT @ selected
        workspace = torch.empty(
            (batch, 4, 512), device=data.device, dtype=torch.float32
        )
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        sub._e668_certificate_partial_reduction_kernel[
            (batch, triton.cdiv(512, 8))
        ](
            data,
            selected,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=88,
            n=512,
            block_cols=8,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        sub._e668_certificate_final_reduction_kernel[(batch,)](
            workspace,
            values,
            safe,
            scores,
            eigen_limit=eigen_margin * 200.0 * 512.0 * eps,
            ordering_limit=0.975 * 100.0 * 512.0 * eps,
            n=512,
            num_warps=8,
            num_stages=1,
        )
        return safe, scores
    finally:
        torch.set_float32_matmul_precision(previous)


def matrix_for(global_seed: int | None):
    declared = BASE_SEED if global_seed is None else _combine(BASE_SEED, global_seed)
    return (
        generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@torch.no_grad()
def validate_dataset(name: str, global_seed: int | None) -> dict:
    matrix, declared = matrix_for(global_seed)
    captured = []

    def wrapper(data, vectors, values, windows, eigen_margin):
        reference = reference_decision(
            data, vectors, values, windows, eigen_margin
        )
        integrated, scores = integrated_decision(
            data, vectors, values, windows, eigen_margin
        )
        captured.append((reference, integrated, scores))
        return ORIGINAL_HELPER(data, vectors, values, windows, eigen_margin)

    sub._e668_certify_mixed512_output = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_HELPER
    if len(captured) != 1:
        raise RuntimeError(f"{name}: expected one E668 certificate, got {len(captured)}")
    reference, integrated, scores = captured[0]
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    parity = bool(torch.equal(reference, integrated))
    row = {
        "name": name,
        "global_seed": global_seed,
        "declared_seed": declared,
        "effective_seed": benchmark_input_seed(declared),
        "lowrank_count": int(reference.numel()),
        "reference_repair_rows": [
            int(item) for item in torch.nonzero(~reference)[:, 0].cpu().tolist()
        ],
        "integrated_repair_rows": [
            int(item) for item in torch.nonzero(~integrated)[:, 0].cpu().tolist()
        ],
        "repair_decision_parity": parity,
        "checker": checker,
        "all_finite": finite,
        "score_ranges": {
            "eigen_min": float(scores[:, 0].amin().item()),
            "eigen_max": float(scores[:, 0].amax().item()),
            "orth_min": float(scores[:, 1].amin().item()),
            "orth_max": float(scores[:, 1].amax().item()),
            "ordering_min": float(scores[:, 2].amin().item()),
            "ordering_max": float(scores[:, 2].amax().item()),
        },
    }
    row["passed"] = bool(parity and checker[0] and finite)
    del output, matrix
    return row


def run_benchmark() -> dict:
    case = BenchCase(16, 512, 2, 32532, "mixed")
    eval_case = _to_eval_case(case)
    set_seed(42)
    eigh_eval._run_single_benchmark(
        eval_case,
        recheck=False,
        max_repeats=1000,
        max_time_ns=5.0e8,
    )
    require_hash("after_leaderboard_prewarm")
    stats = eigh_eval._run_single_benchmark(
        eval_case,
        recheck=True,
        max_repeats=20,
        max_time_ns=10e9,
    )
    if not isinstance(stats, eigh_eval.Stats):
        raise RuntimeError(str(stats))
    require_hash("after_scored_benchmark")
    return {
        "label": case.label,
        "batch": case.batch,
        "n": case.n,
        "cond": case.cond,
        "case": case.case,
        "seed": case.seed,
        "leaderboard_prewarm_ns": 5.0e8,
        "max_repeats": 20,
        "runs": stats.runs,
        "mean_ns": stats.mean,
        "std_ns": stats.std,
        "err_ns": stats.err,
        "best_ns": stats.best,
        "worst_ns": stats.worst,
        "mean_ms": stats.mean / 1.0e6,
        "best_ms": stats.best / 1.0e6,
        "worst_ms": stats.worst / 1.0e6,
        "correctness_rechecked": True,
    }


def emit(line: str, lines: list[str]) -> None:
    print(line, flush=True)
    lines.append(line)


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    log_lines = []
    benchmark = run_benchmark()
    emit(
        f"{benchmark['label']:60s} mean={benchmark['mean_ms']:10.4f} ms "
        f"best={benchmark['best_ms']:10.4f} ms "
        f"worst={benchmark['worst_ms']:10.4f} ms runs={benchmark['runs']:3d}",
        log_lines,
    )
    rows = []
    for name, global_seed in DATASETS:
        row = validate_dataset(name, global_seed)
        rows.append(row)
        emit(
            f"{name:28s} lowrank={row['lowrank_count']:3d} "
            f"reference_repair={row['reference_repair_rows']} "
            f"integrated_repair={row['integrated_repair_rows']} "
            f"parity={row['repair_decision_parity']} "
            f"strict={row['checker'][0]} finite={row['all_finite']}",
            log_lines,
        )
        require_hash(name)
        if not row["passed"]:
            raise RuntimeError(f"integrated parity/strict failure: {name}")

    require_hash("finish")
    environment_after = environment_audit()
    result = {
        "experiment": "E669_mixed512_integrated_abf45789",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "benchmark": benchmark,
        "repair_parity": rows,
        "all_repair_decisions_match": all(
            row["repair_decision_parity"] for row in rows
        ),
        "all_strict_and_finite": all(row["passed"] for row in rows),
        "decision": "PASS",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text("\n".join(log_lines) + "\n")
    print("FINAL_RESULT PASS", flush=True)


if __name__ == "__main__":
    main()
