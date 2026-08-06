"""Diagnose mixed512 rotation-20260704 production nondeterminism."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e702_mixed512_lowrank_internal_newton as e702
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770001
ROTATION = 20260704
REPEATS = 12
OUTPUT = ROOT / "results/e748_production_nondeterminism.json"
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_PIVOT40 = sub._repeated_pivot40_rank32_whiten
ORIGINAL_OWNED_PACKED = sub._mixed512_owned_exact_packed
ORIGINAL_SAFE_BAND = sub._mixed512_safe_native_band


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for_counterexample() -> tuple[torch.Tensor, int]:
    declared = _combine(DECLARED_SEED, ROTATION)
    matrix = generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared),
        "mixed",
    )
    return matrix, declared


def disturb(iteration: int) -> str:
    if iteration % 2 == 0:
        clear_l2_cache()
        return "clear_l2"
    torch.cuda.empty_cache()
    first = torch.empty(
        (3 + iteration % 5, 512, 512),
        device="cuda",
        dtype=torch.float32,
    )
    second = torch.empty(
        (11 + iteration, 384, 384),
        device="cuda",
        dtype=torch.float32,
    )
    first.fill_(float(iteration))
    second.fill_(float(-iteration))
    torch.cuda.synchronize()
    del first, second
    return "allocator_perturb"


def route_information(matrix: torch.Tensor) -> tuple[dict, dict[int, str]]:
    masks = sub.mixed_profile_masks(matrix)
    route_order = (
        "lowrank",
        "unknown",
        "spectrum",
        "band",
        "dense",
        "repeated",
        "clustered",
        "psd",
        "rowscale",
    )
    information = {}
    row_routes = {}
    for name in route_order:
        found = [
            int(value)
            for value in torch.nonzero(masks[name])[:, 0].cpu().tolist()
        ]
        information[name] = {"count": len(found), "global_indices": found}
        for value in found:
            row_routes[value] = name
    return information, row_routes


def orthogonality(output, global_indices: list[int] | None = None) -> dict:
    vectors = output[0].double()
    batch, _, columns = vectors.shape
    identity = torch.eye(
        columns, device=vectors.device, dtype=torch.float64
    ).expand(batch, -1, -1)
    residuals = torch.linalg.matrix_norm(
        vectors.mT @ vectors - identity,
        ord=1,
        dim=(-2, -1),
    )
    eps = torch.finfo(torch.float32).eps
    scaled = residuals / (eps * columns)
    allowed = float(100.0 * eps * columns)
    top_count = min(5, batch)
    top = residuals.topk(top_count)
    mapping = global_indices if global_indices is not None else list(range(batch))
    failing_local = [
        int(value)
        for value in torch.nonzero(residuals > allowed)[:, 0].cpu().tolist()
    ]
    result = {
        "allowed": allowed,
        "worst_local_index": int(top.indices[0].item()),
        "worst_global_index": mapping[int(top.indices[0].item())],
        "worst_residual": float(top.values[0].item()),
        "worst_scaled": float(scaled[top.indices[0]].item()),
        "failing_local_indices": failing_local,
        "failing_global_indices": [mapping[value] for value in failing_local],
        "top5": [
            {
                "local_index": int(index.item()),
                "global_index": mapping[int(index.item())],
                "residual": float(value.item()),
                "scaled": float(scaled[index].item()),
            }
            for value, index in zip(top.values, top.indices)
        ],
    }
    del vectors, identity, residuals, scaled
    return result


def rectangular_orthogonality(vectors: torch.Tensor) -> dict:
    value = vectors.double()
    batch, _, columns = value.shape
    identity = torch.eye(
        columns, device=value.device, dtype=torch.float64
    ).expand(batch, -1, -1)
    residuals = torch.linalg.matrix_norm(
        value.mT @ value - identity,
        ord=1,
        dim=(-2, -1),
    )
    worst = int(residuals.argmax().item())
    result = {
        "batch": batch,
        "rows": int(value.shape[1]),
        "columns": columns,
        "worst_index": worst,
        "worst_residual": float(residuals[worst].item()),
        "worst_scaled_by_fp32_eps_columns": float(
            residuals[worst].item()
            / (torch.finfo(torch.float32).eps * columns)
        ),
    }
    del value, identity, residuals
    return result


def evaluate(
    data: torch.Tensor,
    output,
    global_indices: list[int] | None = None,
) -> dict:
    checker = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "passed": bool(checker[0] and finite),
        "orthogonality": orthogonality(output, global_indices),
    }


@torch.no_grad()
def with_repair_mask(function):
    masks = []

    def certificate(data, vectors, values, windows, eigen_margin):
        repair = e702.certificate_repair_mask(
            data, vectors, values, windows, eigen_margin
        )
        masks.append(repair.detach().clone())
        return ORIGINAL_CERTIFICATE(
            data, vectors, values, windows, eigen_margin
        )

    sub._e668_certify_mixed512_output = certificate
    try:
        output = function()
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"expected one E668 certificate, got {len(masks)}")
    return output, masks[0]


def mask_record(mask: torch.Tensor, lowrank_indices: list[int]) -> dict:
    local = [
        int(value)
        for value in torch.nonzero(mask)[:, 0].cpu().tolist()
    ]
    return {
        "local_indices": local,
        "global_indices": [lowrank_indices[value] for value in local],
    }


@torch.no_grad()
def full_runs(
    matrix: torch.Tensor,
    route_info: dict,
    row_routes: dict[int, str],
) -> list[dict]:
    rows = []
    lowrank_indices = route_info["lowrank"]["global_indices"]
    for iteration in range(REPEATS):
        mode = disturb(iteration)
        output, repair = with_repair_mask(lambda: sub.custom_kernel(matrix))
        checked = evaluate(matrix, output)
        orth = checked["orthogonality"]
        row = {
            "iteration": iteration,
            "disturbance": mode,
            "output_vector_data_ptr": int(output[0].data_ptr()),
            "check": checked,
            "repair_mask": mask_record(repair, lowrank_indices),
            "worst_route": row_routes.get(
                orth["worst_global_index"], "unclassified"
            ),
            "failing_routes": [
                row_routes.get(index, "unclassified")
                for index in orth["failing_global_indices"]
            ],
        }
        rows.append(row)
        print(
            f"full {iteration:02d} {mode} pass={checked['passed']} "
            f"worst={orth['worst_global_index']}:{row['worst_route']} "
            f"orth={orth['worst_residual']:.8f} "
            f"scaled={orth['worst_scaled']:.2f} "
            f"failing={orth['failing_global_indices']} "
            f"repair={row['repair_mask']['global_indices']}",
            flush=True,
        )
        del output
        watchdog(f"full_{iteration}")
    return rows


@torch.no_grad()
def repeated_runs(
    data: torch.Tensor, global_indices: list[int]
) -> list[dict]:
    rows = []
    for iteration in range(REPEATS):
        mode = disturb(iteration)
        captures = []

        def pivot(spaces):
            whitened = ORIGINAL_PIVOT40(spaces)
            captures.append(rectangular_orthogonality(whitened))
            return whitened

        sub._repeated_pivot40_rank32_whiten = pivot
        try:
            output = sub.mixed_repeated_krylov_eigh(data, seed_width=40)
            torch.cuda.synchronize()
        finally:
            sub._repeated_pivot40_rank32_whiten = ORIGINAL_PIVOT40
        if len(captures) != 1:
            raise RuntimeError(f"expected one pivot40 capture, got {len(captures)}")
        checked = evaluate(data, output, global_indices)
        row = {
            "iteration": iteration,
            "disturbance": mode,
            "check": checked,
            "pivot40_whitened": captures[0],
        }
        rows.append(row)
        print(
            f"repeated {iteration:02d} pass={checked['passed']} "
            f"orth={checked['orthogonality']['worst_residual']:.8f} "
            f"pivot_orth={captures[0]['worst_residual']:.8f}",
            flush=True,
        )
        del output
        watchdog(f"repeated_{iteration}")
    return rows


@torch.no_grad()
def lowrank_runs(
    data: torch.Tensor, global_indices: list[int]
) -> list[dict]:
    rows = []
    for iteration in range(REPEATS):
        mode = disturb(iteration)
        positive_checks = []

        def positive(projected):
            output = ORIGINAL_POSITIVE(projected)
            positive_checks.append(evaluate(projected, output))
            return output

        sub._e212_mixed_positive384_eigh = positive
        try:
            output, repair = with_repair_mask(
                lambda: sub._e212_mixed_lowrank512(data)
            )
        finally:
            sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE
        if len(positive_checks) != 1:
            raise RuntimeError(
                f"expected one positive384 capture, got {len(positive_checks)}"
            )
        checked = evaluate(data, output, global_indices)
        row = {
            "iteration": iteration,
            "disturbance": mode,
            "check": checked,
            "repair_mask": mask_record(repair, global_indices),
            "positive384_internal_check": positive_checks[0],
        }
        rows.append(row)
        print(
            f"lowrank {iteration:02d} pass={checked['passed']} "
            f"orth={checked['orthogonality']['worst_residual']:.8f} "
            f"positive_pass={positive_checks[0]['passed']} "
            f"positive_orth="
            f"{positive_checks[0]['orthogonality']['worst_residual']:.8f}",
            flush=True,
        )
        del output
        watchdog(f"lowrank_{iteration}")
    return rows


def band_risk(data: torch.Tensor, output) -> tuple[torch.Tensor, torch.Tensor]:
    products = data @ output[0]
    residual = (
        products - output[0] * output[1][:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    score = residual / (
        torch.finfo(torch.float32).eps * data.shape[-1] * scale
    )
    return score > 100.0, score


@torch.no_grad()
def band_runs(data: torch.Tensor, global_indices: list[int]) -> list[dict]:
    rows = []
    empty = data[:0]
    for iteration in range(REPEATS):
        mode = disturb(iteration)
        _, fast = ORIGINAL_OWNED_PACKED(empty, data, 0)
        risk, score = band_risk(data, fast)
        fast_check = evaluate(data, fast, global_indices)
        safe = ORIGINAL_SAFE_BAND(data)
        safe_check = evaluate(data, safe, global_indices)
        row = {
            "iteration": iteration,
            "disturbance": mode,
            "fast_check_before_guard": fast_check,
            "guard_risk_local_indices": [
                int(value)
                for value in torch.nonzero(risk)[:, 0].cpu().tolist()
            ],
            "guard_risk_global_indices": [
                global_indices[int(value)]
                for value in torch.nonzero(risk)[:, 0].cpu().tolist()
            ],
            "guard_score_max": float(score.amax().item()),
            "safe_cluster2_check": safe_check,
        }
        rows.append(row)
        print(
            f"band {iteration:02d} fast={fast_check['passed']} "
            f"fast_orth={fast_check['orthogonality']['worst_residual']:.8f} "
            f"risk={row['guard_risk_global_indices']} "
            f"score={row['guard_score_max']:.2f} "
            f"safe={safe_check['passed']} "
            f"safe_orth={safe_check['orthogonality']['worst_residual']:.8f}",
            flush=True,
        )
        del fast, safe
        watchdog(f"band_{iteration}")
    return rows


def summary(rows: list[dict], check_key: str = "check") -> dict:
    checks = [row[check_key] for row in rows]
    return {
        "runs": len(rows),
        "passes": sum(check["passed"] for check in checks),
        "failures": sum(not check["passed"] for check in checks),
        "worst_orth_residual": max(
            check["orthogonality"]["worst_residual"] for check in checks
        ),
        "worst_orth_scaled": max(
            check["orthogonality"]["worst_scaled"] for check in checks
        ),
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E748 current production nondeterminism diagnosis",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "rotation": ROTATION,
        "repeats": REPEATS,
    }
    matrix, declared = matrix_for_counterexample()
    result["declared_seed"] = declared
    result["effective_seed"] = benchmark_input_seed(declared)
    route_info, row_routes = route_information(matrix)
    result["routes"] = route_info
    result["full_runs"] = full_runs(matrix, route_info, row_routes)
    result["full_summary"] = summary(result["full_runs"])
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    repeated_indices = route_info["repeated"]["global_indices"]
    lowrank_indices = route_info["lowrank"]["global_indices"]
    band_indices = route_info["band"]["global_indices"]
    result["repeated_runs"] = repeated_runs(
        matrix[torch.tensor(repeated_indices, device=matrix.device)].contiguous(),
        repeated_indices,
    )
    result["repeated_summary"] = summary(result["repeated_runs"])
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    result["lowrank_runs"] = lowrank_runs(
        matrix[torch.tensor(lowrank_indices, device=matrix.device)].contiguous(),
        lowrank_indices,
    )
    result["lowrank_summary"] = summary(result["lowrank_runs"])
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    observed_failing_routes = sorted({
        route
        for row in result["full_runs"]
        for route in row["failing_routes"]
    })
    result["observed_failing_routes"] = observed_failing_routes
    if "band" in observed_failing_routes:
        result["band_runs"] = band_runs(
            matrix[torch.tensor(band_indices, device=matrix.device)].contiguous(),
            band_indices,
        )
        result["band_fast_summary"] = summary(
            result["band_runs"], "fast_check_before_guard"
        )
        result["band_safe_summary"] = summary(
            result["band_runs"], "safe_cluster2_check"
        )

    result["comparison"] = {
        "full_failures": result["full_summary"]["failures"],
        "failing_routes": observed_failing_routes,
        "repeated_direct_failures": result["repeated_summary"]["failures"],
        "lowrank_direct_failures": result["lowrank_summary"]["failures"],
        "band_fast_failures": (
            result.get("band_fast_summary", {}).get("failures")
        ),
        "band_safe_failures": (
            result.get("band_safe_summary", {}).get("failures")
        ),
    }
    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    result["decision"] = "DIAGNOSIS_COMPLETE"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "full": result["full_summary"],
        "failing_routes": observed_failing_routes,
        "repeated": result["repeated_summary"],
        "lowrank": result["lowrank_summary"],
        "band_fast": result.get("band_fast_summary"),
        "band_safe": result.get("band_safe_summary"),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
