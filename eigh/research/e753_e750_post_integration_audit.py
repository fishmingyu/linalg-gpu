"""E753 post-integration audit for guarded pure-dense1024 root CQR skip."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e739_dense1024_steps_cqr_combo as harness
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
RESULT_PATH = ROOT / "results/e753_e750_post_integration_audit.json"
ROTATIONS = (
    16,
    17,
    18,
    5906,
    5907,
    5908,
    99172,
    99173,
    99174,
    101,
    1009,
    4093,
    8191,
    16381,
    32749,
    65521,
    131071,
    262139,
    524287,
    1048573,
    2000003,
    314159,
    271828,
    161803,
)
EXTRA_WINDOW = (7, 8, -4, 5)
EXPECTED_REPAIRS = {
    "actual": [],
    "rotation_17": [1],
    "rotation_5908": [47],
}

ORIGINAL_DENSE512 = sub.dense512_manual_eigh
ORIGINAL_CERTIFICATE = sub._certify_eigh_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


def finite_output(output) -> bool:
    return all(torch.isfinite(item).all().item() for item in output)


def source_audit() -> dict:
    dense_source = inspect.getsource(sub._dense_1024_specialized)
    recursion_source = inspect.getsource(ORIGINAL_DENSE512)
    checks = {
        "pure_route_identity_gate": (
            "leaf_eigh_fn is _e507_dense1024_leaf_eigh_skip_newton"
            in dense_source
        ),
        "root_skip_uses_pure_gate": (
            "root_asymmetric_skip_final_low_cqr=pure_dense_route"
            in dense_source
        ),
        "extra_window_uses_pure_gate": (
            "if pure_dense_route:" in dense_source
            and "certificate_windows += ((7, 8, -4, 5),)" in dense_source
        ),
        "root_skip_forwarded_once": (
            recursion_source.count("root_asymmetric_skip_final_low_cqr") == 2
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "line_anchors": {
            "dense_specialized": inspect.getsourcelines(
                sub._dense_1024_specialized
            )[1],
            "dense512_manual": inspect.getsourcelines(ORIGINAL_DENSE512)[1],
        },
    }


@contextmanager
def counted_current(counters: dict):
    def counted_dense512(*args, **kwargs):
        matrix = args[0] if args else kwargs["data"]
        root_skip = bool(
            kwargs.get("root_asymmetric_skip_final_low_cqr", False)
        )
        counters["dense512_calls"].append(
            {"shape": list(matrix.shape), "root_skip": root_skip}
        )
        if root_skip:
            counters["root_skip_activations"] += 1
        return ORIGINAL_DENSE512(*args, **kwargs)

    def counted_certificate(
        data,
        vectors,
        values,
        windows=(),
        **kwargs,
    ):
        has_extra = EXTRA_WINDOW in windows
        counters["certificate_calls"].append(
            {
                "shape": list(data.shape),
                "has_e750_extra_window": has_extra,
                "window_count": len(windows),
            }
        )
        if has_extra:
            counters["extra_window_activations"] += 1
        return ORIGINAL_CERTIFICATE(data, vectors, values, windows, **kwargs)

    sub.dense512_manual_eigh = counted_dense512
    sub._certify_eigh_output = counted_certificate
    try:
        yield
    finally:
        sub.dense512_manual_eigh = ORIGINAL_DENSE512
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@torch.no_grad()
def counted_case(data: torch.Tensor) -> dict:
    counters = {
        "root_skip_activations": 0,
        "extra_window_activations": 0,
        "dense512_calls": [],
        "certificate_calls": [],
    }
    with counted_current(counters):
        output = sub.custom_kernel(data)
    check = check_implementation(data, output)
    result = {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": finite_output(output),
        "counters": counters,
    }
    del output
    return result


@contextmanager
def dynamic_old_root_cqr_baseline(counters: dict | None = None):
    if counters is None:
        counters = {"forced_root_cqr": 0, "removed_extra_window": 0}

    def baseline_dense512(*args, **kwargs):
        if kwargs.get("root_asymmetric_skip_final_low_cqr", False):
            counters["forced_root_cqr"] += 1
        kwargs["root_asymmetric_skip_final_low_cqr"] = False
        return ORIGINAL_DENSE512(*args, **kwargs)

    def baseline_certificate(
        data,
        vectors,
        values,
        windows=(),
        **kwargs,
    ):
        if EXTRA_WINDOW in windows:
            counters["removed_extra_window"] += 1
            windows = tuple(window for window in windows if window != EXTRA_WINDOW)
        return ORIGINAL_CERTIFICATE(data, vectors, values, windows, **kwargs)

    sub.dense512_manual_eigh = baseline_dense512
    sub._certify_eigh_output = baseline_certificate
    try:
        yield
    finally:
        sub.dense512_manual_eigh = ORIGINAL_DENSE512
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@torch.no_grad()
def baseline_parent(data: torch.Tensor, counters: dict | None = None):
    with dynamic_old_root_cqr_baseline(counters):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    return harness.elapsed(function)


@torch.no_grad()
def paired_current_baseline(data: torch.Tensor, pairs: int) -> dict:
    current = lambda: sub.custom_kernel(data)
    baseline = lambda: baseline_parent(data)
    for function in (current, baseline, baseline, current):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"current": [], "dynamic_old_root_cqr": []}
    gains = []
    for pair in range(pairs):
        order = (
            (("current", current), ("dynamic_old_root_cqr", baseline))
            if pair % 2 == 0
            else (("dynamic_old_root_cqr", baseline), ("current", current))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        gain = local["dynamic_old_root_cqr"] - local["current"]
        gains.append(gain)
        print(
            f"parent pair={pair + 1:02d}/{pairs} "
            f"current={local['current']:.6f} "
            f"baseline={local['dynamic_old_root_cqr']:.6f} "
            f"gain={gain:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_integrated_gains_ms": gains,
        "median_paired_integrated_gain_ms": statistics.median(gains),
        "current_wins": sum(value > 0.0 for value in gains),
    }


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    harness.EXPECTED_HASH = EXPECTED_HASH
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "E753 E750 post-integration audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_modified": False,
        "accepted_concurrent_integration": "E751 band race fix remains current",
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "source_audit": source_audit(),
        "actual_plus_24": {},
    }
    all_correct = True
    actual = harness.matrix_for()
    for index, rotation in enumerate((None, *ROTATIONS)):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else harness.matrix_for(rotation)
        audit = harness.audited_parent(data, "production")
        expected = EXPECTED_REPAIRS.get(label, [])
        mask_equal = audit["certificate_repair_indices"] == expected
        row_safe = bool(audit["strict"] and audit["finite"] and mask_equal)
        all_correct &= row_safe
        result["actual_plus_24"][label] = {
            "audit": audit,
            "expected_repair_indices": expected,
            "repair_mask_equal": mask_equal,
            "safe": row_safe,
        }
        print(
            f"audit {index + 1:02d}/{len(ROTATIONS) + 1} {label} "
            f"strict={audit['strict']} finite={audit['finite']} "
            f"repairs={audit['certificate_repair_indices']} "
            f"expected={expected}",
            flush=True,
        )
        if rotation is not None:
            del data
    result["actual_plus_24_all_strict_finite_expected_masks"] = all_correct

    cases = {
        "pure_dense1024": actual,
        "mixed1024": generate_input(
            60, 1024, 2, benchmark_input_seed(770002), "mixed"
        ),
        "dense2048": generate_input(
            8, 2048, 1, benchmark_input_seed(224466), "dense"
        ),
    }
    result["activation_audit"] = {
        name: counted_case(data) for name, data in cases.items()
    }
    pure_counts = result["activation_audit"]["pure_dense1024"]["counters"]
    pure_ok = (
        pure_counts["root_skip_activations"] == 1
        and pure_counts["extra_window_activations"] == 1
    )
    isolation_ok = all(
        result["activation_audit"][name]["strict"]
        and result["activation_audit"][name]["finite"]
        and result["activation_audit"][name]["counters"][
            "root_skip_activations"
        ]
        == 0
        and result["activation_audit"][name]["counters"][
            "extra_window_activations"
        ]
        == 0
        for name in ("mixed1024", "dense2048")
    )
    result["activation_gates"] = {
        "pure_root_skip_and_extra_window_once": pure_ok,
        "mixed1024_dense2048_both_zero": isolation_ok,
    }

    baseline_counters = {"forced_root_cqr": 0, "removed_extra_window": 0}
    baseline_output = baseline_parent(actual, baseline_counters)
    baseline_check = check_implementation(actual, baseline_output)
    result["dynamic_baseline_smoke"] = {
        "checker": list(baseline_check),
        "finite": finite_output(baseline_output),
        "counters": baseline_counters,
    }
    del baseline_output
    result["scored_actual_parent16"] = paired_current_baseline(actual, 16)
    timing = result["scored_actual_parent16"]
    result["gates"] = {
        "source_audit": result["source_audit"]["all_checks_pass"],
        "actual_plus_24_strict_finite_expected_masks": all_correct,
        "pure_activation_once": pure_ok,
        "mixed1024_dense2048_zero_activation": isolation_ok,
        "dynamic_old_root_cqr_baseline_strict_finite": (
            bool(baseline_check[0])
            and result["dynamic_baseline_smoke"]["finite"]
            and baseline_counters["forced_root_cqr"] == 1
            and baseline_counters["removed_extra_window"] == 1
        ),
        "current_faster_than_baseline": (
            timing["median_paired_integrated_gain_ms"] > 0.0
        ),
        "current_wins_at_least_12_of_16": timing["current_wins"] >= 12,
    }
    result["decision"] = "PASS" if all(result["gates"].values()) else "FAIL"
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gates": result["gates"],
                "integrated_gain_ms": timing[
                    "median_paired_integrated_gain_ms"
                ],
                "current_wins": timing["current_wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
