"""E750 guarded root-CQR skip diagnosis and fixed-window screen."""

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
from research import e749_dense1024_root_final_cqr_skip as e749
from reference import check_implementation


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
RESULT_PATH = ROOT / "results/e750_dense1024_root_skip_guard.json"
ROTATIONS = e749.WIDE_ROTATIONS
CURRENT_WINDOWS = (
    (1, 4, -16, 17),
    (1, 2, -16, 17),
    (3, 4, -16, 17),
)
GUARD_OPTIONS = {
    "last_leaf_mid_w9": CURRENT_WINDOWS + ((7, 8, -4, 5),),
    "last_leaf_mid_w17": CURRENT_WINDOWS + ((7, 8, -8, 9),),
    "last_leaf_mid_w33": CURRENT_WINDOWS + ((7, 8, -16, 17),),
}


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
def raw_root_skip_capture(capture: dict):
    original_certificate = sub._certify_eigh_output

    def bypass_certificate(data, vectors, values, *args, **kwargs):
        capture["certificate_windows"] = [list(row) for row in args[0]]
        return vectors, values

    with e749.candidate_patch():
        sub._certify_eigh_output = bypass_certificate
        try:
            yield
        finally:
            sub._certify_eigh_output = original_certificate


@torch.no_grad()
def raw_candidate(data: torch.Tensor):
    capture = {}
    with raw_root_skip_capture(capture):
        output = sub.custom_kernel(data)
    return output, capture


@contextmanager
def guarded_candidate_patch(windows, calls: dict | None = None):
    if calls is None:
        calls = {"activated": [], "passthrough": []}
    original_certificate = sub._certify_eigh_output

    def guarded_certificate(
        data,
        vectors,
        values,
        original_windows=(),
        **kwargs,
    ):
        # The E749 route counter is populated before dense512_manual_eigh
        # returns to _dense_1024_specialized and invokes its certificate.
        # Override windows only for that pure route.  E744 mixed and n2048
        # certificates retain their exact current arguments.
        selected = windows if calls["activated"] else original_windows
        return original_certificate(data, vectors, values, selected, **kwargs)

    with e749.candidate_patch(calls):
        sub._certify_eigh_output = guarded_certificate
        try:
            yield
        finally:
            sub._certify_eigh_output = original_certificate


@torch.no_grad()
def guarded_parent(
    data: torch.Tensor,
    windows,
    calls: dict | None = None,
):
    with guarded_candidate_patch(windows, calls):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited_guarded_parent(data: torch.Tensor, windows) -> dict:
    keys = e749.harness.row_keys(data)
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
            target.extend(e749.harness.row_keys(matrix))
        return original_eigh(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return original_certificate(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    # Install the audit wrapper first; guarded_candidate_patch captures it as
    # the authoritative certificate and forwards the enlarged fixed windows.
    sub._certify_eigh_output = certificate_wrapper
    try:
        with guarded_candidate_patch(windows, calls):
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
def guarded_isolation(windows) -> dict:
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
        output = guarded_parent(data, windows, calls)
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
    orth_allowed = 100.0 * n * eps
    orth_risk = orth_by_column.amax(dim=1) / orth_allowed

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
    del a, q, l, aq, ql, eigen_by_column, eigen_risk_by_column
    del gram, orth_by_column, reconstruction, recon_by_column
    return result


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    e749.harness.EXPECTED_HASH = EXPECTED_HASH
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
        "experiment": "E750 guarded root-CQR skip",
        "phase": "raw_actual_plus_24_full_diagnostics",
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
    total_unsafe_rows = 0
    unsafe_columns = set()
    for index, rotation in enumerate((None, *ROTATIONS)):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = e749.harness.matrix_for(rotation)
        output, capture = raw_candidate(data)
        row = full_row_diagnostics(data, output)
        row["bypassed_certificate_windows"] = capture["certificate_windows"]
        result["diagnostics"][label] = row
        total_unsafe_rows += len(row["unsafe_row_indices"])
        for unsafe_row in row["unsafe_rows"]:
            unsafe_columns.update(unsafe_row["failed_eigen_columns"])
        print(
            f"raw {index + 1:02d}/{len(ROTATIONS) + 1} {label} "
            f"strict={row['strict']} unsafe={row['unsafe_row_indices']} "
            f"max_eigen={row['max_eigen_risk']:.3f} "
            f"max_recon={row['max_reconstruction_risk']:.3f} "
            f"max_orth={row['max_orthogonality_risk']:.3f}",
            flush=True,
        )
        del output, data
    result["raw_summary"] = {
        "case_count": len(ROTATIONS) + 1,
        "total_unsafe_rows": total_unsafe_rows,
        "union_failed_eigen_columns": sorted(unsafe_columns),
        "actual_unsafe_rows": result["diagnostics"]["actual"][
            "unsafe_row_indices"
        ],
    }

    # Screen increasingly wide fixed windows around the midpoint of the last
    # n256 leaf.  A guard is acceptable only if every raw-unsafe row is sent
    # to exact repair and every final output passes the full checker.
    result["guard_options"] = {}
    selected_name = None
    selected_windows = None
    for option_name, windows in GUARD_OPTIONS.items():
        option_rows = {}
        option_safe = True
        total_repairs = 0
        missed_rows = []
        for index, rotation in enumerate((None, *ROTATIONS)):
            label = "actual" if rotation is None else f"rotation_{rotation}"
            data = e749.harness.matrix_for(rotation)
            audit = audited_guarded_parent(data, windows)
            expected_unsafe = set(
                result["diagnostics"][label]["unsafe_row_indices"]
            )
            repaired = set(audit["certificate_repair_indices"])
            missed = sorted(expected_unsafe - repaired)
            row_safe = bool(audit["strict"] and audit["finite"] and not missed)
            option_safe &= row_safe
            total_repairs += len(repaired)
            if missed:
                missed_rows.append({"case": label, "rows": missed})
            option_rows[label] = {
                "audit": audit,
                "raw_unsafe_rows": sorted(expected_unsafe),
                "all_raw_unsafe_repaired": not missed,
                "safe": row_safe,
            }
            print(
                f"guard {option_name} {index + 1:02d}/{len(ROTATIONS) + 1} "
                f"{label} strict={audit['strict']} finite={audit['finite']} "
                f"repairs={sorted(repaired)} missed={missed}",
                flush=True,
            )
            del data
        actual_repairs = option_rows["actual"]["audit"][
            "certificate_repair_indices"
        ]
        result["guard_options"][option_name] = {
            "windows": [list(row) for row in windows],
            "selected_column_count": len(window_indices(windows)),
            "added_column_count": (
                len(window_indices(windows))
                - len(window_indices(CURRENT_WINDOWS))
            ),
            "rows": option_rows,
            "all_25_strict_finite_no_missed_unsafe": option_safe,
            "actual_repair_indices": actual_repairs,
            "total_repairs_across_25": total_repairs,
            "missed_rows": missed_rows,
        }
        if option_safe and not actual_repairs and selected_name is None:
            selected_name = option_name
            selected_windows = windows

    result["selected_guard"] = selected_name
    if selected_windows is None:
        result["decision"] = "NO_GO_NO_FIXED_WINDOW_GUARD"
        result["submission_sha256_after"] = source_hash()
        assert_hash("no_guard")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["isolation"] = guarded_isolation(selected_windows)
    isolation_ok = all(
        row["strict"]
        and row["finite"]
        and row["candidate_activations"] == 0
        for row in result["isolation"].values()
    )
    result["isolation_ok"] = isolation_ok
    actual = e749.harness.matrix_for()
    result["parent32"] = e749.harness.paired_functions(
        lambda: sub.custom_kernel(actual),
        lambda: guarded_parent(actual, selected_windows),
        32,
        "parent_guarded_root_skip",
    )
    timing = result["parent32"]
    selected_row = result["guard_options"][selected_name]
    result["gates"] = {
        "guard_all_25_strict_finite_no_missed_unsafe": selected_row[
            "all_25_strict_finite_no_missed_unsafe"
        ],
        "actual_zero_exact_repair": not selected_row[
            "actual_repair_indices"
        ],
        "mixed1024_dense2048_zero_activation": isolation_ok,
        "parent_saving_at_least_0_5_ms": (
            timing["median_paired_saving_ms"] >= 0.5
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
                "raw_summary": result["raw_summary"],
                "selected_guard": selected_name,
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
