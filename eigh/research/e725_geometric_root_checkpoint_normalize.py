"""Ablate geometric1024's sole A^4 root CQR checkpoint.

The primary candidate replaces only ``_e470_geometric_cqr352(basis)`` with
in-place column normalization.  If that candidate fails on the actual raw
route, a no-checkpoint variant is screened as the one allowed fallback.  All
later A^2, active352 Householder completion, leaf solve, and certificate logic
remain production-identical.
"""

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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
GPU1_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703, 987654321, 7919, 3)
OUTPUT = ROOT / "results/e725_geometric_root_checkpoint_normalize.json"
LOG = ROOT / "results/e725_geometric_root_checkpoint_normalize.log"
ORIGINAL_ROUTE = sub._lowrank_geometric352_eigh
ORIGINAL_CQR = sub._e470_geometric_cqr352
ORIGINAL_CERTIFICATE = sub._certify_geometric_output
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def foreign_gpu_processes() -> list[dict]:
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 4
            and fields[1].removeprefix("GPU-") == GPU1_UUID
            and int(fields[0]) != os.getpid()
        ):
            rows.append(
                {
                    "pid": int(fields[0]),
                    "uuid": fields[1],
                    "used_memory_mib": fields[2],
                    "process_name": fields[3],
                }
            )
    return rows


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != GPU1_UUID:
        raise RuntimeError(f"wrong physical GPU1 at {stage}: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}")
    foreign = foreign_gpu_processes()
    if foreign:
        raise RuntimeError(f"GPU1 not exclusive at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "logical_device": device,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_route(name: str, mode: str):
    source = inspect.getsource(ORIGINAL_ROUTE)
    if source.count("def _lowrank_geometric352_eigh(") != 1:
        raise RuntimeError("geometric route definition changed")
    source = source.replace(
        "def _lowrank_geometric352_eigh(", f"def {name}(", 1
    )
    anchor = "        basis = _e470_geometric_cqr352(basis)\n"
    if source.count(anchor) != 1:
        raise RuntimeError("geometric root CQR anchor changed")
    if mode == "normalize":
        replacement = "        basis = normalize_columns_(basis)\n"
    elif mode == "skip":
        replacement = ""
    else:
        raise ValueError(mode)
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(anchor, replacement, 1), __file__, "exec"), namespace)
    return namespace[name]


NORMALIZE_ROUTE = build_route(
    "e725_geometric_root_checkpoint_normalize", "normalize"
)
SKIP_ROUTE = build_route("e725_geometric_root_checkpoint_skip", "skip")
ROUTES = {
    "production": ORIGINAL_ROUTE,
    "normalize": NORMALIZE_ROUTE,
    "skip": SKIP_ROUTE,
}


@contextmanager
def patched(mode: str):
    sub._lowrank_geometric352_eigh = ROUTES[mode]
    try:
        yield
    finally:
        sub._lowrank_geometric352_eigh = ORIGINAL_ROUTE


def matrix_for(rotation: int | None = None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            60,
            1024,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_geometric_spectrum",
        ),
        declared,
    )


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


def output_check(data: torch.Tensor, output) -> dict:
    checked = check_implementation(data, output)
    finite = finite_output(output)
    return {
        "checker": [bool(checked[0]), checked[1]],
        "finite": finite,
        "passed": bool(checked[0] and finite),
    }


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def raw_audit(data: torch.Tensor, mode: str) -> dict:
    try:
        output = ROUTES[mode](data)
        result = output_check(data, output)
        result["error"] = None
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "checker": [False, "candidate raised before checker"],
            "finite": False,
            "passed": False,
            "error": repr(error),
        }


@torch.no_grad()
def certified_audit(data: torch.Tensor, mode: str) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = (
                certificate_keys if state["in_certificate"] else outside_keys
            )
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

    with patched(mode):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_geometric_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
            torch.cuda.synchronize()
        except Exception as error:
            torch.cuda.synchronize()
            return {
                "checker": [False, "candidate raised before checker"],
                "finite": False,
                "passed": False,
                "certificate_calls": state["certificate_calls"],
                "certificate_repair_indices": [],
                "outside_certificate_exact_indices": [],
                "error": repr(error),
            }
        finally:
            sub._certify_geometric_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH

    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact repair rows: {unknown[:2]}")
    result = output_check(data, output)
    result.update(
        {
            "certificate_calls": state["certificate_calls"],
            "certificate_repair_indices": sorted(
                {index_by_key[key] for key in certificate_keys}
            ),
            "outside_certificate_exact_indices": sorted(
                {index_by_key[key] for key in outside_keys}
            ),
            "error": None,
        }
    )
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, mode: str):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def checkpoint_input(data: torch.Tensor) -> torch.Tensor:
    rank = 352
    eye = torch.eye(1024, device=data.device).expand(data.shape[0], -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return data @ (data @ eye[:, :, :rank])
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{index + 1}")
        if index % 8 == 7:
            foreign = foreign_gpu_processes()
            if foreign:
                raise RuntimeError(
                    f"GPU1 lost exclusivity during {label}: {foreign}"
                )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    lines = []
    before = environment("start")
    actual, _ = matrix_for(None)

    actual_production_raw = raw_audit(actual, "production")
    actual_normalize_raw = raw_audit(actual, "normalize")
    selected = "normalize"
    skip_screen = None
    if not actual_normalize_raw["passed"]:
        skip_screen = raw_audit(actual, "skip")
        selected = "skip" if skip_screen["passed"] else "normalize"
    print(
        f"actual_screen normalize={actual_normalize_raw['passed']} "
        f"skip={None if skip_screen is None else skip_screen['passed']} "
        f"selected={selected}",
        flush=True,
    )

    checks = []
    all_safe = True
    all_masks_equal = True
    for rotation in (None, *ROTATIONS):
        data, declared = (
            (actual, DECLARED_SEED) if rotation is None else matrix_for(rotation)
        )
        production_raw = (
            actual_production_raw
            if rotation is None
            else raw_audit(data, "production")
        )
        candidate_raw = (
            actual_normalize_raw
            if rotation is None and selected == "normalize"
            else skip_screen
            if rotation is None and selected == "skip"
            else raw_audit(data, selected)
        )
        production_certified = certified_audit(data, "production")
        candidate_certified = certified_audit(data, selected)
        masks_equal = bool(
            production_certified["certificate_calls"]
            == candidate_certified["certificate_calls"]
            and production_certified["certificate_repair_indices"]
            == candidate_certified["certificate_repair_indices"]
            and production_certified["outside_certificate_exact_indices"]
            == candidate_certified["outside_certificate_exact_indices"]
        )
        safe = bool(
            production_raw["passed"]
            and candidate_raw["passed"]
            and production_certified["passed"]
            and candidate_certified["passed"]
            and masks_equal
        )
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "production_raw": production_raw,
            "candidate_raw": candidate_raw,
            "production_certified": production_certified,
            "candidate_certified": candidate_certified,
            "repair_masks_equal": masks_equal,
            "safe": safe,
        }
        checks.append(row)
        all_safe &= safe
        all_masks_equal &= masks_equal
        line = (
            f"rotation={rotation} raw={candidate_raw['passed']} "
            f"cert={candidate_certified['passed']} masks_equal={masks_equal} "
            f"repair={production_certified['certificate_repair_indices']}/"
            f"{candidate_certified['certificate_repair_indices']} outside="
            f"{production_certified['outside_certificate_exact_indices']}/"
            f"{candidate_certified['outside_certificate_exact_indices']}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"check_{rotation}")
        if rotation is not None:
            del data

    checkpoint = checkpoint_input(actual)
    checkpoint_candidate = checkpoint.clone()
    stage24 = paired(
        lambda: ORIGINAL_CQR(checkpoint),
        lambda: sub.normalize_columns_(checkpoint_candidate)
        if selected == "normalize"
        else checkpoint_candidate,
        24,
        "stage",
        lines,
    )
    environment("before_parent32")
    parent32 = paired(
        lambda: parent(actual, "production"),
        lambda: parent(actual, selected),
        32,
        "parent",
        lines,
    )
    gate = bool(
        all_safe and parent32["median_paired_saving_ms"] >= 0.3
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_CORRECTNESS_OR_MASK" if not all_safe else "NO_GO_PARENT_GATE"
    )
    after = environment("finish")
    result = {
        "experiment": "E725 geometric1024 A4 root checkpoint ablation",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "prior_art": {
            "BW463_to_E470": (
                "optimized the same CQR implementation but retained a CQR; "
                "did not test normalize/skip"
            ),
            "current_combination": (
                "active352 completion plus integrated staged sign and "
                "16-column magnitude-aware certificate"
            ),
        },
        "scope": {
            "selected_mode": selected,
            "changed": (
                "only _e470_geometric_cqr352 after the first A2/A2 range; "
                "normalize candidate primary, skip only if normalize actual raw failed"
            ),
            "retained": [
                "the later single A2 application",
                "active352 Householder completion and its Newton correction",
                "n352 magnitude leaf and integrated staged sign",
                "geometric certificate and exact repair",
            ],
        },
        "actual_screen": {
            "production_raw": actual_production_raw,
            "normalize_raw": actual_normalize_raw,
            "skip_raw_if_screened": skip_screen,
        },
        "checks": checks,
        "actual_plus_seven_raw_cert_strict_finite_masks_equal": all_safe,
        "all_repair_masks_equal": all_masks_equal,
        "stage24": stage24,
        "parent32": parent32,
        "gate": {
            "all_raw_cert_strict_finite_masks_equal": all_safe,
            "required_parent_paired_saving_ms": 0.3,
            "parent_paired_saving_at_least_0_3ms": (
                parent32["median_paired_saving_ms"] >= 0.3
            ),
            "passed": gate,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(
        f"decision={decision} mode={selected} safe={all_safe} "
        f"saving={parent32['median_paired_saving_ms']:+.6f} "
        f"wins={parent32['candidate_wins']}/32"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": decision,
                "selected": selected,
                "all_safe": all_safe,
                "masks_equal": all_masks_equal,
                "stage24": stage24,
                "parent32": parent32,
                "gate": gate,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
