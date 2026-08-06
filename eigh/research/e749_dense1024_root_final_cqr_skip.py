"""E749 pure-dense1024 root final-low-CQR skip experiment."""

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
RESULT_PATH = ROOT / "results/e749_dense1024_root_final_cqr_skip.json"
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


def build_root_skip_dense512():
    source = inspect.getsource(ORIGINAL_DENSE512)
    if source.count("def dense512_manual_eigh(") != 1:
        raise RuntimeError("dense512 definition anchor changed")
    source = source.replace(
        "def dense512_manual_eigh(",
        "def e749_dense512_manual_eigh_root_skip(",
        1,
    )
    signature_anchor = (
        "    root_asymmetric_complete_qr: bool = False,\n"
        "    child_asymmetric_high_iterations: int | None = None,"
    )
    signature_replacement = (
        "    root_asymmetric_complete_qr: bool = False,\n"
        "    root_asymmetric_skip_final_low_cqr: bool = False,\n"
        "    child_asymmetric_high_iterations: int | None = None,"
    )
    if source.count(signature_anchor) != 1:
        raise RuntimeError("root skip signature anchor changed")
    source = source.replace(signature_anchor, signature_replacement, 1)
    root_call_anchor = (
        "            asymmetric_complete_qr=root_asymmetric_complete_qr,\n"
        "        )\n"
        "        child_basis, leaves = spectral_split_fast_cholesky("
    )
    root_call_replacement = (
        "            asymmetric_complete_qr=root_asymmetric_complete_qr,\n"
        "            asymmetric_skip_final_low_cqr=(\n"
        "                root_asymmetric_skip_final_low_cqr\n"
        "            ),\n"
        "        )\n"
        "        child_basis, leaves = spectral_split_fast_cholesky("
    )
    if source.count(root_call_anchor) != 1:
        raise RuntimeError("root split call anchor changed")
    source = source.replace(root_call_anchor, root_call_replacement, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e749_dense512_manual_eigh_root_skip"], source


ROOT_SKIP_DENSE512, ROOT_SKIP_SOURCE = build_root_skip_dense512()


@contextmanager
def candidate_patch(calls: dict | None = None):
    if calls is None:
        calls = {"activated": [], "passthrough": []}

    def route_dense512(*args, **kwargs):
        # E743's child skip is true only for the explicit E507 pure leaf.  Use
        # it as the already integrated route-local identity; all shared paths
        # remain exact passthroughs to the original function.
        activate = bool(
            kwargs.get("child_asymmetric_skip_final_low_cqr", False)
        )
        matrix = args[0] if args else kwargs["data"]
        row = {
            "shape": list(matrix.shape),
            "root_complete_qr": bool(
                kwargs.get("root_asymmetric_complete_qr", False)
            ),
            "child_skip_final_low_cqr": bool(
                kwargs.get("child_asymmetric_skip_final_low_cqr", False)
            ),
        }
        calls["activated" if activate else "passthrough"].append(row)
        if not activate:
            return ORIGINAL_DENSE512(*args, **kwargs)
        kwargs["root_asymmetric_skip_final_low_cqr"] = True
        return ROOT_SKIP_DENSE512(*args, **kwargs)

    sub.dense512_manual_eigh = route_dense512
    try:
        yield
    finally:
        sub.dense512_manual_eigh = ORIGINAL_DENSE512


@contextmanager
def mode_patch(mode: str, calls: dict | None = None):
    if mode == "production":
        yield
    elif mode == "candidate":
        with candidate_patch(calls):
            yield
    else:
        raise ValueError(mode)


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
    original_eigh = torch.linalg.eigh
    original_certificate = sub._certify_eigh_output

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(harness.row_keys(matrix))
        return original_eigh(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return original_certificate(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    with mode_patch(mode, calls):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = original_certificate
            torch.linalg.eigh = original_eigh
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
def audit_rows(rotations, *, include_actual: bool) -> tuple[dict, bool]:
    rows = {}
    safe = True
    sequence = (None, *rotations) if include_actual else rotations
    for index, rotation in enumerate(sequence):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = harness.matrix_for(rotation)
        production = audited_parent(data, "production")
        candidate = audited_parent(data, "candidate")
        parity = masks_equal(production, candidate)
        row_safe = bool(candidate["strict"] and candidate["finite"] and parity)
        rows[label] = {
            "production": production,
            "candidate": candidate,
            "certificate_masks_equal": parity,
            "safe": row_safe,
        }
        safe &= row_safe
        print(
            f"audit {index + 1:02d}/{len(sequence)} {label} "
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
def isolation_checks() -> dict:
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
        output = parent(data, "candidate", calls)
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
    if len(WIDE_ROTATIONS) < 24:
        raise RuntimeError("wide screen requires at least 24 rotations")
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
        "experiment": "E749 pure dense1024 root final low CQR skip",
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
        "candidate": (
            "current E743 pure dense1024 plus "
            "root_asymmetric_skip_final_low_cqr=True"
        ),
        "retained": [
            "root fixed complete QR",
            "current child final-low skip",
            "E743 s20 repaired leaf",
            "full1024 Newton/Rayleigh/certificate",
            "all E744 mixed1024 behavior",
        ],
        "source_construction": {
            "new_parameter_occurrences": ROOT_SKIP_SOURCE.count(
                "root_asymmetric_skip_final_low_cqr"
            ),
            "root_skip_forward_occurrences": ROOT_SKIP_SOURCE.count(
                "asymmetric_skip_final_low_cqr=("
            ),
            "static_whole_route": True,
            "dynamic_host_sync_added": False,
        },
    }

    actual_rows, actual_safe = audit_rows(
        ACTUAL_ROTATIONS, include_actual=True
    )
    result["actual_plus_4"] = actual_rows
    result["actual_plus_4_safe"] = actual_safe
    if not actual_safe:
        result["decision"] = "NO_GO_ACTUAL_PLUS_4"
        result["submission_sha256_after"] = source_hash()
        assert_hash("actual_failure")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    wide_rows, wide_safe = audit_rows(WIDE_ROTATIONS, include_actual=False)
    result["wide24"] = wide_rows
    result["wide24_safe"] = wide_safe
    if not wide_safe:
        result["decision"] = "NO_GO_WIDE_DRIFT"
        result["submission_sha256_after"] = source_hash()
        assert_hash("wide_failure")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["isolation"] = isolation_checks()
    isolation_ok = all(
        row["strict"]
        and row["finite"]
        and row["candidate_activations"] == 0
        for row in result["isolation"].values()
    )
    result["isolation_ok"] = isolation_ok
    actual = harness.matrix_for()
    result["parent32"] = harness.paired_functions(
        lambda: parent(actual, "production"),
        lambda: parent(actual, "candidate"),
        32,
        "parent_AB",
    )
    timing = result["parent32"]
    result["gates"] = {
        "actual_plus_4_strict_finite_masks": actual_safe,
        "wide24_strict_finite_masks": wide_safe,
        "mixed1024_dense2048_zero_activation": isolation_ok,
        "parent_saving_at_least_0_3_ms": (
            timing["median_paired_saving_ms"] >= 0.3
        ),
        "parent_candidate_wins_at_least_20_of_32": (
            timing["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "gates": result["gates"],
                "parent_saving_ms": timing["median_paired_saving_ms"],
                "parent_wins": timing["candidate_wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
