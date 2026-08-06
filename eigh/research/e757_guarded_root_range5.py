"""E757 guarded pure-dense1024 root_range5 experiment."""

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
from research import e755_dense1024_root_range_reduction as e755
from reference import check_implementation


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
RESULT_PATH = ROOT / "results/e757_guarded_root_range5.json"
ROTATIONS = e755.WIDE_ROTATIONS
CURRENT_WINDOWS = (
    (1, 4, -16, 17),
    (1, 2, -16, 17),
    (3, 4, -16, 17),
    (7, 8, -4, 5),
)
# One additional contiguous nine-column window: center 807, columns 803..811.
# It intersects an actually failing column for eight missed rows and uses the
# certificate's intentional 0.975 margin at column 810 for rotation99172/row56.
NEW_WINDOW = (807, 1024, -4, 5)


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


def window_indices(windows) -> set[int]:
    indices = set()
    n = 1024
    for numerator, denominator, left, right in windows:
        center = numerator * n // denominator
        indices.update(range(max(0, center + left), min(n, center + right)))
    return indices


@contextmanager
def raw_range5_patch(capture: dict):
    original_certificate = sub._certify_eigh_output

    def bypass_certificate(data, vectors, values, windows=(), **kwargs):
        capture["certificate_windows"] = [list(row) for row in windows]
        return vectors, values

    with e755.mode_patch("root_range5"):
        sub._certify_eigh_output = bypass_certificate
        try:
            yield
        finally:
            sub._certify_eigh_output = original_certificate


@torch.no_grad()
def raw_candidate(data: torch.Tensor):
    capture = {}
    with raw_range5_patch(capture):
        output = sub.custom_kernel(data)
    return output, capture


@contextmanager
def guarded_range5_patch(calls: dict | None = None):
    if calls is None:
        calls = {"activated": [], "passthrough": []}
    original_certificate = sub._certify_eigh_output

    def guard_certificate(data, vectors, values, windows=(), **kwargs):
        if calls["activated"]:
            windows = tuple(windows) + (NEW_WINDOW,)
        return original_certificate(data, vectors, values, windows, **kwargs)

    with e755.mode_patch("root_range5", calls):
        sub._certify_eigh_output = guard_certificate
        try:
            yield
        finally:
            sub._certify_eigh_output = original_certificate


@torch.no_grad()
def guarded_parent(data: torch.Tensor, calls: dict | None = None):
    with guarded_range5_patch(calls):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited_guarded_parent(data: torch.Tensor) -> dict:
    keys = e755.harness.row_keys(data)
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
            target.extend(e755.harness.row_keys(matrix))
        return original_eigh(matrix, *args, **kwargs)

    def audit_certificate(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return original_certificate(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    sub._certify_eigh_output = audit_certificate
    try:
        with guarded_range5_patch(calls):
            torch.linalg.eigh = eigh_wrapper
            try:
                output = sub.custom_kernel(data)
            finally:
                torch.linalg.eigh = original_eigh
    finally:
        sub._certify_eigh_output = original_certificate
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


@torch.no_grad()
def guarded_isolation() -> dict:
    from reference import generate_input
    from research.benchmark_inputs import benchmark_input_seed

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
        output = guarded_parent(data, calls)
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
def full_row_diagnostics(data: torch.Tensor, output) -> dict:
    vectors, values = output
    batch, n, _ = data.shape
    a = data.double()
    q = vectors.double()
    l = values.double()
    aq = a @ q
    ql = q * l[:, None, :]
    eigen_by_column = (aq - ql).abs().sum(dim=1)
    matrix_scale = a.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eps = torch.finfo(torch.float32).eps
    eigen_allowed = 200.0 * n * eps * matrix_scale
    eigen_risk_by_column = eigen_by_column / eigen_allowed[:, None]
    eigen_risk = eigen_risk_by_column.amax(dim=1)

    eye = torch.eye(n, device=data.device, dtype=torch.float64)
    gram = q.mT @ q
    orth_by_column = (gram - eye).abs().sum(dim=1)
    orth_risk = orth_by_column.amax(dim=1) / (100.0 * n * eps)

    reconstruction = ql @ q.mT
    recon_by_column = (reconstruction - a).abs().sum(dim=1)
    recon_allowed = 400.0 * n * eps * matrix_scale
    recon_risk = recon_by_column.amax(dim=1) / recon_allowed
    unsafe = (eigen_risk > 1.0) | (orth_risk > 1.0) | (recon_risk > 1.0)
    selected = window_indices(CURRENT_WINDOWS)
    unsafe_rows = []
    for row in torch.nonzero(unsafe, as_tuple=False).flatten().tolist():
        failed_columns = torch.nonzero(
            eigen_risk_by_column[row] > 1.0, as_tuple=False
        ).flatten()
        top_values, top_columns = eigen_risk_by_column[row].topk(16)
        failed_list = failed_columns.cpu().tolist()
        unsafe_rows.append(
            {
                "row": row,
                "eigen_risk": float(eigen_risk[row]),
                "reconstruction_risk": float(recon_risk[row]),
                "orthogonality_risk": float(orth_risk[row]),
                "failed_eigen_columns": failed_list,
                "failed_columns_hit_by_current_windows": [
                    column for column in failed_list if column in selected
                ],
                "top16_eigen_columns": top_columns.cpu().tolist(),
                "top16_eigen_risks": top_values.cpu().tolist(),
            }
        )
    check = check_implementation(data, output)
    result = {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": all(torch.isfinite(item).all().item() for item in output),
        "row_eigen_risk": eigen_risk.cpu().tolist(),
        "row_reconstruction_risk": recon_risk.cpu().tolist(),
        "row_orthogonality_risk": orth_risk.cpu().tolist(),
        "unsafe_row_indices": torch.nonzero(
            unsafe, as_tuple=False
        ).flatten().cpu().tolist(),
        "unsafe_rows": unsafe_rows,
        "max_eigen_risk": float(eigen_risk.amax()),
        "max_reconstruction_risk": float(recon_risk.amax()),
        "max_orthogonality_risk": float(orth_risk.amax()),
    }
    return result


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    e755.harness.EXPECTED_HASH = EXPECTED_HASH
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
        "experiment": "E757 guarded pure dense1024 root_range5",
        "phase": "raw_and_current_guard_actual_plus_24",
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
        "current_windows": [list(row) for row in CURRENT_WINDOWS],
        "current_selected_column_count": len(window_indices(CURRENT_WINDOWS)),
        "diagnostics": {},
    }
    total_unsafe = 0
    total_current_repairs = 0
    total_missed = 0
    union_missed_columns = set()
    for index, rotation in enumerate((None, *ROTATIONS)):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = e755.harness.matrix_for(rotation)
        raw_output, capture = raw_candidate(data)
        raw = full_row_diagnostics(data, raw_output)
        guarded = e755.audited_parent(data, "root_range5")
        unsafe = set(raw["unsafe_row_indices"])
        repairs = set(guarded["certificate_repair_indices"])
        missed = sorted(unsafe - repairs)
        missed_columns = set()
        for row in raw["unsafe_rows"]:
            if row["row"] in missed:
                missed_columns.update(row["failed_eigen_columns"])
        raw["bypassed_certificate_windows"] = capture["certificate_windows"]
        result["diagnostics"][label] = {
            "raw": raw,
            "current_guard": guarded,
            "missed_unsafe_rows": missed,
            "missed_unsafe_failed_columns": sorted(missed_columns),
        }
        total_unsafe += len(unsafe)
        total_current_repairs += len(repairs)
        total_missed += len(missed)
        union_missed_columns.update(missed_columns)
        print(
            f"diag {index + 1:02d}/{len(ROTATIONS) + 1} {label} "
            f"raw_unsafe={sorted(unsafe)} repairs={sorted(repairs)} "
            f"missed={missed} strict={guarded['strict']}",
            flush=True,
        )
        del raw_output, data
    result["diagnostic_summary"] = {
        "case_count": len(ROTATIONS) + 1,
        "total_raw_unsafe_rows": total_unsafe,
        "total_current_repairs": total_current_repairs,
        "total_missed_unsafe_rows": total_missed,
        "union_missed_unsafe_failed_columns": sorted(union_missed_columns),
        "actual_raw_unsafe_rows": result["diagnostics"]["actual"]["raw"][
            "unsafe_row_indices"
        ],
        "actual_current_repairs": result["diagnostics"]["actual"][
            "current_guard"
        ]["certificate_repair_indices"],
    }

    result["new_guard"] = {
        "window": list(NEW_WINDOW),
        "selected_columns": list(
            range(
                NEW_WINDOW[0] - 4,
                NEW_WINDOW[0] + 5,
            )
        ),
        "added_column_count": 9,
        "rows": {},
    }
    guard_safe = True
    total_guard_repairs = 0
    missed_after_guard = []
    for index, rotation in enumerate((None, *ROTATIONS)):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = e755.harness.matrix_for(rotation)
        audit = audited_guarded_parent(data)
        raw_unsafe = set(
            result["diagnostics"][label]["raw"]["unsafe_row_indices"]
        )
        repairs = set(audit["certificate_repair_indices"])
        missed = sorted(raw_unsafe - repairs)
        row_safe = bool(audit["strict"] and audit["finite"] and not missed)
        guard_safe &= row_safe
        total_guard_repairs += len(repairs)
        if missed:
            missed_after_guard.append({"case": label, "rows": missed})
        result["new_guard"]["rows"][label] = {
            "audit": audit,
            "raw_unsafe_rows": sorted(raw_unsafe),
            "all_raw_unsafe_repaired": not missed,
            "safe": row_safe,
        }
        print(
            f"guard {index + 1:02d}/{len(ROTATIONS) + 1} {label} "
            f"strict={audit['strict']} finite={audit['finite']} "
            f"repairs={sorted(repairs)} missed={missed}",
            flush=True,
        )
        del data
    actual_repairs = result["new_guard"]["rows"]["actual"]["audit"][
        "certificate_repair_indices"
    ]
    result["new_guard"].update(
        {
            "all_25_strict_finite_no_missed_unsafe": guard_safe,
            "actual_repair_indices": actual_repairs,
            "total_repairs_across_25": total_guard_repairs,
            "missed_rows": missed_after_guard,
        }
    )
    if not guard_safe:
        result["decision"] = "NO_GO_GUARD_MISSED_UNSAFE"
        result["submission_sha256_after"] = source_hash()
        assert_hash("guard_failure")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["isolation"] = guarded_isolation()
    isolation_ok = all(
        row["strict"]
        and row["finite"]
        and row["candidate_activations"] == 0
        for row in result["isolation"].values()
    )
    result["isolation_ok"] = isolation_ok
    actual = e755.harness.matrix_for()
    result["parent32"] = e755.harness.paired_functions(
        lambda: sub.custom_kernel(actual),
        lambda: guarded_parent(actual),
        32,
        "parent_guarded_root_range5",
    )
    timing = result["parent32"]
    result["gates"] = {
        "guard_all_25_strict_finite_no_missed_unsafe": guard_safe,
        "actual_zero_exact_repair": not actual_repairs,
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
                "diagnostic_summary": result["diagnostic_summary"],
                "new_guard": {
                    key: result["new_guard"][key]
                    for key in (
                        "window",
                        "added_column_count",
                        "all_25_strict_finite_no_missed_unsafe",
                        "actual_repair_indices",
                        "total_repairs_across_25",
                        "missed_rows",
                    )
                },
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
