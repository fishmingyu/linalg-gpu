"""E755 pure-dense1024 root range-step reduction screen."""

from __future__ import annotations

from contextlib import contextmanager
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
from research import e739_dense1024_steps_cqr_combo as harness
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
RESULT_PATH = ROOT / "results/e755_dense1024_root_range_reduction.json"
ACTUAL_ROTATIONS = (17, 5907, 99173, 20260703)
WIDE_ROTATIONS = (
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
MODES = {"root_range5": 5, "root_range4": 4}

ORIGINAL_DENSE512 = sub.dense512_manual_eigh
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh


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


@contextmanager
def mode_patch(mode: str, calls: dict | None = None):
    if mode == "production":
        yield
        return
    root_range = MODES[mode]
    if calls is None:
        calls = {"activated": [], "passthrough": []}

    def route_dense512(*args, **kwargs):
        matrix = args[0] if args else kwargs["data"]
        activate = bool(
            kwargs.get("root_asymmetric_skip_final_low_cqr", False)
        )
        row = {
            "shape": list(matrix.shape),
            "original_root_range": int(kwargs.get("root_range", -1)),
            "candidate_root_range": root_range if activate else None,
            "root_reorth": int(kwargs.get("root_reorth", -1)),
            "root_skip_final_low_cqr": bool(
                kwargs.get("root_asymmetric_skip_final_low_cqr", False)
            ),
        }
        calls["activated" if activate else "passthrough"].append(row)
        if activate:
            kwargs["root_range"] = root_range
        return ORIGINAL_DENSE512(*args, **kwargs)

    sub.dense512_manual_eigh = route_dense512
    try:
        yield
    finally:
        sub.dense512_manual_eigh = ORIGINAL_DENSE512


@torch.no_grad()
def parent(data: torch.Tensor, mode: str, calls: dict | None = None):
    with mode_patch(mode, calls):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited_parent(data: torch.Tensor, mode: str) -> dict:
    keys = harness.row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    certificate_keys = []
    outside_keys = []
    state = {"in_certificate": False, "certificate_calls": 0}
    calls = {"activated": [], "passthrough": []}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(harness.row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    with mode_patch(mode, calls):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH
    check = check_implementation(data, output)
    result = {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": all(torch.isfinite(item).all().item() for item in output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
        "route_calls": calls,
    }
    del output
    return result


def masks_equal(production: dict, candidate: dict) -> bool:
    return (
        candidate["certificate_calls"] == production["certificate_calls"]
        and candidate["certificate_repair_indices"]
        == production["certificate_repair_indices"]
        and candidate["outside_certificate_exact_indices"]
        == production["outside_certificate_exact_indices"]
    )


@torch.no_grad()
def audit_mode(mode: str, rotations, *, include_actual: bool) -> tuple[dict, bool]:
    rows = {}
    safe = True
    sequence = (None, *rotations) if include_actual else rotations
    for index, rotation in enumerate(sequence):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = harness.matrix_for(rotation)
        production = audited_parent(data, "production")
        candidate = audited_parent(data, mode)
        parity = masks_equal(production, candidate)
        # Repair masks are audited but not required to match: the integrated
        # E750 certificate is explicitly allowed to send newly risky rows to
        # exact repair.  Safety here is the final full checker plus finiteness.
        row_safe = bool(candidate["strict"] and candidate["finite"])
        rows[label] = {
            "production": production,
            "candidate": candidate,
            "certificate_masks_equal": parity,
            "safe": row_safe,
        }
        safe &= row_safe
        print(
            f"{mode} {index + 1:02d}/{len(sequence)} {label} "
            f"strict={candidate['strict']} finite={candidate['finite']} "
            f"masks_equal={parity} "
            f"prod_repair={production['certificate_repair_indices']} "
            f"cand_repair={candidate['certificate_repair_indices']}",
            flush=True,
        )
        del data
        if not row_safe:
            break
    return rows, safe


@torch.no_grad()
def isolation_checks(mode: str) -> dict:
    cases = {
        "mixed1024": generate_input(
            60, 1024, 2, benchmark_input_seed(770002), "mixed"
        ),
        "dense2048": generate_input(
            8, 2048, 1, benchmark_input_seed(224466), "dense"
        ),
    }
    rows = {}
    for name, data in cases.items():
        calls = {"activated": [], "passthrough": []}
        output = parent(data, mode, calls)
        check = check_implementation(data, output)
        rows[name] = {
            "checker": list(check),
            "strict": bool(check[0]),
            "finite": all(torch.isfinite(item).all().item() for item in output),
            "candidate_activations": len(calls["activated"]),
            "route_calls": calls,
        }
        del output, data
    return rows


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
        "experiment": "E755 pure dense1024 root range reduction",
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
        "scope": {
            "production_root_range": 6,
            "production_root_reorth": 3,
            "candidate_root_ranges": [5, 4],
            "activation_gate": "current E750 root skip true (pure E507 route)",
            "retained": (
                "E750 child schedule/s20 leaf/7-over-8 guard and E751 current"
            ),
            "dynamic_host_sync_added": False,
        },
        "modes": {},
    }
    actual = harness.matrix_for()
    for mode in MODES:
        mode_result = {}
        actual_rows, actual_safe = audit_mode(
            mode, ACTUAL_ROTATIONS, include_actual=True
        )
        mode_result["actual_plus_4"] = actual_rows
        mode_result["actual_plus_4_safe"] = actual_safe
        if not actual_safe:
            mode_result["decision"] = "NO_GO_ACTUAL_PLUS_4"
            result["modes"][mode] = mode_result
            continue

        wide_rows, wide_safe = audit_mode(
            mode, WIDE_ROTATIONS, include_actual=False
        )
        mode_result["wide24"] = wide_rows
        mode_result["wide24_safe"] = wide_safe
        if not wide_safe:
            mode_result["decision"] = "NO_GO_WIDE24"
            result["modes"][mode] = mode_result
            continue

        mode_result["isolation"] = isolation_checks(mode)
        isolation_ok = all(
            row["strict"]
            and row["finite"]
            and row["candidate_activations"] == 0
            for row in mode_result["isolation"].values()
        )
        mode_result["isolation_ok"] = isolation_ok
        mode_result["parent32"] = harness.paired_functions(
            lambda: parent(actual, "production"),
            lambda mode=mode: parent(actual, mode),
            32,
            f"parent_{mode}",
        )
        timing = mode_result["parent32"]
        mode_result["gates"] = {
            "actual_plus_4_strict_finite_masks_audited": actual_safe,
            "wide24_strict_finite_masks_audited": wide_safe,
            "mixed1024_dense2048_zero_activation": isolation_ok,
            "parent_saving_at_least_0_3_ms": (
                timing["median_paired_saving_ms"] >= 0.3
            ),
            "parent_candidate_wins_at_least_20_of_32": (
                timing["candidate_wins"] >= 20
            ),
        }
        mode_result["decision"] = (
            "GO" if all(mode_result["gates"].values()) else "NO_GO"
        )
        result["modes"][mode] = mode_result

    go_modes = [
        mode for mode, row in result["modes"].items() if row["decision"] == "GO"
    ]
    result["go_modes"] = go_modes
    result["selected_mode"] = (
        max(
            go_modes,
            key=lambda mode: result["modes"][mode]["parent32"][
                "median_paired_saving_ms"
            ],
        )
        if go_modes
        else None
    )
    result["decision"] = "GO" if go_modes else "NO_GO"
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "go_modes": go_modes,
                "selected_mode": result["selected_mode"],
                "modes": {
                    mode: {
                        "decision": row["decision"],
                        "saving_ms": row.get("parent32", {}).get(
                            "median_paired_saving_ms"
                        ),
                        "wins": row.get("parent32", {}).get("candidate_wins"),
                    }
                    for mode, row in result["modes"].items()
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
