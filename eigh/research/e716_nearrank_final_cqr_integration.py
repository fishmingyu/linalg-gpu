"""Post-integration validation of nearrank-only final-low-CQR removal."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh
SAVED_BASELINE = ROOT / "results/e710_complete_qr_skip_final_cqr.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def matrix_for(case: str, rotation: int | None = None) -> torch.Tensor:
    if case == "pure_dense1024":
        declared, condition, structure = 75342, 2, "dense"
    elif case == "nearrank1024":
        declared, condition, structure = 770005, 0, "nearrank"
    else:
        raise ValueError(case)
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(
        60,
        1024,
        condition,
        benchmark_input_seed(declared),
        structure,
    )


@contextmanager
def pre_integration_baseline(enabled: bool):
    if enabled:
        def force_false(*args, **kwargs):
            kwargs["skip_final_low_cqr"] = False
            return ORIGINAL_FINISH(*args, **kwargs)

        sub._asymmetric_split_finish = force_false
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def audited_parent(data: torch.Tensor, baseline: bool) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    with pre_integration_baseline(baseline):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH
    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact-repair rows: {unknown[:2]}")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
    }
    del output
    return result


@torch.no_grad()
def coverage(case: str) -> dict:
    data = matrix_for(case)
    calls = []

    def recorder(matrix, eye, low_projector, low, **kwargs):
        calls.append({
            "matrix_shape": list(matrix.shape),
            "low_shape": list(low.shape),
            "complete_qr": bool(kwargs.get("complete_qr", False)),
            "skip_final_low_cqr": bool(
                kwargs.get("skip_final_low_cqr", False)
            ),
        })
        return ORIGINAL_FINISH(matrix, eye, low_projector, low, **kwargs)

    sub._asymmetric_split_finish = recorder
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH
    result = {
        "calls": calls,
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output, data
    return result


@torch.no_grad()
def parent(data: torch.Tensor, baseline: bool):
    with pre_integration_baseline(baseline):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(data: torch.Tensor) -> dict:
    baseline = lambda: parent(data, True)
    integrated = lambda: parent(data, False)
    for function in (baseline, integrated, integrated, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"pre_integration_baseline": [], "integrated": []}
    savings = []
    for pair in range(16):
        functions = (
            (("pre_integration_baseline", baseline), ("integrated", integrated))
            if pair % 2 == 0
            else (("integrated", integrated), ("pre_integration_baseline", baseline))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(
            local["pre_integration_baseline"] - local["integrated"]
        )
    return {
        "pairs": 16,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "integrated_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def saved_nearrank_masks() -> dict[str, dict]:
    payload = json.loads(SAVED_BASELINE.read_text())
    rows = payload["cases"]["nearrank1024"]["checks"]
    return {
        row["label"]: {
            "certificate_repair_indices": row["production"][
                "certificate_repair_indices"
            ],
            "outside_certificate_exact_indices": row["production"][
                "outside_certificate_exact_indices"
            ],
            "certificate_calls": row["production"]["certificate_calls"],
        }
        for row in rows
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E716 nearrank-only final-low-CQR integration",
        "transition": {
            "previous_sha256": "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27",
            "current_sha256": EXPECTED_HASH,
        },
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "coverage": {},
        "checks": [],
    }
    pure_coverage = coverage("pure_dense1024")
    nearrank_coverage = coverage("nearrank1024")
    result["coverage"] = {
        "pure_dense1024": pure_coverage,
        "nearrank1024": nearrank_coverage,
    }
    pure_complete = [
        row for row in pure_coverage["calls"] if row["complete_qr"]
    ]
    nearrank_true = [
        row
        for row in nearrank_coverage["calls"]
        if row["skip_final_low_cqr"]
    ]
    coverage_ok = bool(
        pure_coverage["checker"][0]
        and pure_coverage["finite"]
        and {(row["low_shape"][-2], row["low_shape"][-1]) for row in pure_complete}
        == {(1024, 512), (512, 256)}
        and all(not row["skip_final_low_cqr"] for row in pure_coverage["calls"])
        and len(nearrank_true) == 1
        and nearrank_true[0]["low_shape"][-2:] == [768, 384]
        and nearrank_true[0]["complete_qr"]
        and nearrank_coverage["checker"][0]
        and nearrank_coverage["finite"]
    )
    result["coverage_ok"] = coverage_ok

    saved = saved_nearrank_masks()
    actual = matrix_for("nearrank1024")
    all_safe = True
    for rotation in (None, *ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else matrix_for("nearrank1024", rotation)
        baseline = audited_parent(data, True)
        integrated = audited_parent(data, False)
        expected = saved[label]
        saved_equal = bool(
            integrated["certificate_repair_indices"]
            == expected["certificate_repair_indices"]
            and integrated["outside_certificate_exact_indices"]
            == expected["outside_certificate_exact_indices"]
            and integrated["certificate_calls"] == expected["certificate_calls"]
        )
        runtime_equal = bool(
            integrated["certificate_repair_indices"]
            == baseline["certificate_repair_indices"]
            and integrated["outside_certificate_exact_indices"]
            == baseline["outside_certificate_exact_indices"]
            and integrated["certificate_calls"] == baseline["certificate_calls"]
        )
        safe = bool(
            baseline["checker"][0]
            and baseline["finite"]
            and integrated["checker"][0]
            and integrated["finite"]
            and saved_equal
            and runtime_equal
        )
        result["checks"].append({
            "label": label,
            "saved_baseline_masks": expected,
            "runtime_baseline": baseline,
            "integrated": integrated,
            "saved_masks_equal": saved_equal,
            "runtime_masks_equal": runtime_equal,
            "safe": safe,
        })
        all_safe = all_safe and safe
        print(
            f"{label} strict={integrated['checker'][0]} "
            f"finite={integrated['finite']} saved_equal={saved_equal} "
            f"runtime_equal={runtime_equal} "
            f"repair={integrated['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["parent16"] = paired(actual)
    timing = result["parent16"]
    result["gates"] = {
        "coverage_exact": coverage_ok,
        "actual_plus_4_strict_finite_masks_equal": all_safe,
        "paired_saving_positive": timing["median_paired_saving_ms"] > 0.0,
        "integrated_wins_at_least_12_of_16": timing["integrated_wins"] >= 12,
    }
    result["decision"] = (
        "PASS" if all(result["gates"].values()) else "FAIL"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e716_nearrank_final_cqr_integration.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "coverage_ok": coverage_ok,
        "saving_ms": timing["median_paired_saving_ms"],
        "wins": timing["integrated_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
