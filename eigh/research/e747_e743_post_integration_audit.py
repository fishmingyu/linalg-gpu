"""E747 post-integration audit for the E743 pure-dense1024 schedule."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e739_dense1024_steps_cqr_combo as harness
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
RESULT_PATH = ROOT / "results/e747_e743_post_integration_audit.json"
OLD_E743_PATH = ROOT / "results/e743_dense1024_leaf_repair_steps20.json"
ROTATIONS = (17, 5907, 99173, 20260703)

ORIGINAL_E507 = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_S20_KERNEL_FN = sub._e743_dense1024_solve256_kernel
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_DENSE512 = sub.dense512_manual_eigh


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


def masks(audit: dict) -> dict:
    return {
        "certificate_calls": audit["certificate_calls"],
        "certificate_repair_indices": audit["certificate_repair_indices"],
        "outside_certificate_exact_indices": audit[
            "outside_certificate_exact_indices"
        ],
    }


def source_audit() -> dict:
    e507_source = inspect.getsource(ORIGINAL_E507)
    dense_source = inspect.getsource(sub._dense_1024_specialized)
    recursion_source = inspect.getsource(ORIGINAL_DENSE512)
    custom_source = inspect.getsource(sub.custom_kernel)
    shared_source = inspect.getsource(sub._e208_dense1024_leaf_eigh)
    lines = {
        "e507": inspect.getsourcelines(ORIGINAL_E507)[1],
        "dense_specialized": inspect.getsourcelines(
            sub._dense_1024_specialized
        )[1],
        "dense512_manual": inspect.getsourcelines(ORIGINAL_DENSE512)[1],
        "custom_kernel": inspect.getsourcelines(sub.custom_kernel)[1],
    }
    checks = {
        "e507_launches_s20": (
            "_e743_dense1024_solve256_kernel().launch" in e507_source
        ),
        "e507_retains_adjacent_repair": (
            "repair_twisted256_adjacent" in e507_source
        ),
        "e507_retains_wy_backtransform": (
            "_tensor_wy_backtransform_saved_" in e507_source
        ),
        "dense_gate_is_e507_identity": (
            "leaf_eigh_fn is _e507_dense1024_leaf_eigh_skip_newton"
            in dense_source
        ),
        "child_skip_forwarded_only_to_child_split": (
            recursion_source.count("asymmetric_skip_final_low_cqr=(") == 1
            and "child_asymmetric_skip_final_low_cqr"
            in recursion_source
        ),
        "custom_pure_route_supplies_e507": (
            custom_source.count(
                "leaf_eigh_fn=_e507_dense1024_leaf_eigh_skip_newton"
            )
            == 2
        ),
        "shared_leaf_still_launches_s26": (
            "_e208_solve256_kernel().launch" in shared_source
            and "_e743_dense1024_solve256_kernel" not in shared_source
        ),
    }
    return {
        "line_anchors": lines,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


class CountingKernel:
    def __init__(self, kernel, counters: dict):
        self.kernel = kernel
        self.counters = counters

    def launch(self, *args, **kwargs):
        self.counters["s20_launches"] += 1
        return self.kernel.launch(*args, **kwargs)


@contextmanager
def counted_integrated(counters: dict):
    kernel = ORIGINAL_S20_KERNEL_FN()
    proxy = CountingKernel(kernel, counters)

    def counted_kernel_fn():
        return proxy

    def counted_e507(leaves: torch.Tensor):
        counters["e507_calls"].append(list(leaves.shape))
        return ORIGINAL_E507(leaves)

    def counted_split(matrix: torch.Tensor, **kwargs):
        skip = bool(kwargs.get("asymmetric_skip_final_low_cqr", False))
        counters["split_calls"].append(
            {"shape": list(matrix.shape), "skip_final_low_cqr": skip}
        )
        if skip:
            counters["skip_final_low_cqr_true"] += 1
        return ORIGINAL_SPLIT(matrix, **kwargs)

    sub._e507_dense1024_leaf_eigh_skip_newton = counted_e507
    sub._e743_dense1024_solve256_kernel = counted_kernel_fn
    sub.spectral_split_fast_cholesky = counted_split
    try:
        yield
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
        sub._e743_dense1024_solve256_kernel = ORIGINAL_S20_KERNEL_FN
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def counted_case(data: torch.Tensor) -> dict:
    counters = {
        "e507_calls": [],
        "s20_launches": 0,
        "skip_final_low_cqr_true": 0,
        "split_calls": [],
    }
    with counted_integrated(counters):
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
def dynamic_s26_cqr_baseline(counters: dict | None = None):
    if counters is None:
        counters = {"leaf_calls": [], "forced_cqr_calls": 0}

    @torch.no_grad()
    def baseline_leaf(leaves: torch.Tensor):
        counters["leaf_calls"].append(list(leaves.shape))
        return sub._e208_dense1024_leaf_eigh(leaves, final_newton=False)

    def baseline_dense512(*args, **kwargs):
        # The production identity gate observes baseline_leaf as the explicit
        # pure leaf; override only its child finish back to the old CQR path.
        if kwargs.get("child_asymmetric_skip_final_low_cqr", False):
            counters["forced_cqr_calls"] += 1
        kwargs["child_asymmetric_skip_final_low_cqr"] = False
        return ORIGINAL_DENSE512(*args, **kwargs)

    sub._e507_dense1024_leaf_eigh_skip_newton = baseline_leaf
    sub.dense512_manual_eigh = baseline_dense512
    try:
        yield
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
        sub.dense512_manual_eigh = ORIGINAL_DENSE512


@torch.no_grad()
def baseline_parent(data: torch.Tensor, counters: dict | None = None):
    with dynamic_s26_cqr_baseline(counters):
        return sub.custom_kernel(data)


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

    old = json.loads(OLD_E743_PATH.read_text())
    old_rows = old["screens"]["steps20"]
    result = {
        "experiment": "E747 E743 post-integration audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_modified": False,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "accepted_concurrent_integration": (
            "E744 mixed1024 CUDA is part of current baseline"
        ),
        "source_audit": source_audit(),
        "actual_plus_4": {},
    }

    actual = harness.matrix_for()
    all_parity = True
    all_safe = True
    for rotation in (None, *ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else harness.matrix_for(rotation)
        current = harness.audited_parent(data, "production")
        expected_old = old_rows[label]["audit"]
        parity = masks(current) == masks(expected_old)
        safe = bool(current["strict"] and current["finite"] and parity)
        all_parity &= parity
        all_safe &= safe
        result["actual_plus_4"][label] = {
            "current": current,
            "old_e743_masks": masks(expected_old),
            "mask_parity": parity,
            "safe": safe,
        }
        print(
            f"{label} strict={current['strict']} finite={current['finite']} "
            f"mask_parity={parity} "
            f"repair={current['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data
    result["actual_plus_4_all_safe"] = all_safe
    result["actual_plus_4_all_old_mask_parity"] = all_parity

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
    isolation_ok = all(
        result["activation_audit"][name]["strict"]
        and result["activation_audit"][name]["finite"]
        and not result["activation_audit"][name]["counters"]["e507_calls"]
        and result["activation_audit"][name]["counters"]["s20_launches"] == 0
        and result["activation_audit"][name]["counters"][
            "skip_final_low_cqr_true"
        ]
        == 0
        for name in ("mixed1024", "dense2048")
    )
    pure_counts = result["activation_audit"]["pure_dense1024"]["counters"]
    pure_activation_ok = (
        len(pure_counts["e507_calls"]) == 1
        and pure_counts["s20_launches"] == 1
        and pure_counts["skip_final_low_cqr_true"] == 1
    )
    result["activation_gates"] = {
        "pure_dense1024_exactly_one_e507_s20_skip": pure_activation_ok,
        "mixed1024_dense2048_zero_e507_s20_skip": isolation_ok,
    }

    baseline_counters = {"leaf_calls": [], "forced_cqr_calls": 0}
    baseline_output = baseline_parent(actual, baseline_counters)
    baseline_check = check_implementation(actual, baseline_output)
    result["dynamic_baseline_smoke"] = {
        "checker": list(baseline_check),
        "finite": finite_output(baseline_output),
        "counters": baseline_counters,
    }
    del baseline_output
    result["parent16_current_vs_dynamic_s26_cqr"] = harness.paired_functions(
        lambda: sub.custom_kernel(actual),
        lambda: baseline_parent(actual),
        16,
        "integrated_vs_s26_cqr",
    )

    timing = result["parent16_current_vs_dynamic_s26_cqr"]
    result["gates"] = {
        "source_route_audit": result["source_audit"]["all_checks_pass"],
        "actual_plus_4_strict_finite_old_masks": all_safe,
        "pure_activation_exactly_once": pure_activation_ok,
        "mixed1024_dense2048_zero_activation": isolation_ok,
        "dynamic_baseline_strict_finite": (
            bool(baseline_check[0])
            and result["dynamic_baseline_smoke"]["finite"]
        ),
        "integrated_wins_at_least_12_of_16": timing["candidate_wins"] >= 12,
        # paired_functions names first lambda production, second candidate;
        # here saving=integrated-baseline, so E743 gain is its negation.
        "integrated_faster_than_baseline": (
            timing["median_paired_saving_ms"] < 0.0
        ),
    }
    result["integrated_gain_ms"] = -timing["median_paired_saving_ms"]
    # The generic helper counts the second function's wins.  Record the
    # directly relevant integrated wins as well.
    result["integrated_wins"] = sum(
        value < 0.0 for value in timing["paired_savings_ms"]
    )
    result["gates"]["integrated_wins_at_least_12_of_16"] = (
        result["integrated_wins"] >= 12
    )
    result["decision"] = (
        "PASS" if all(result["gates"].values()) else "FAIL"
    )
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gates": result["gates"],
                "integrated_gain_ms": result["integrated_gain_ms"],
                "integrated_wins": result["integrated_wins"],
                "generic_second_function_wins": timing["candidate_wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
