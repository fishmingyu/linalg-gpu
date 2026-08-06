"""Independent wide-seed and parent32 audit of E627 in-place polar affine."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
import research.e623_mixed1024_polar_schedule as e623
from research.bw483_tridiag40_split4_audit import exact_mask
from utils import clear_l2_cache


EXPECTED_HASH = (
    "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e627_inplace_post_polar_gpu3_audit.json"
PRIMARY_EVIDENCE = ROOT / "results/e627_inplace_post_polar.txt"
ACTUAL_EFFECTIVE_SEED = 770044
WIDE_INDICES = (1, 4, 7, 12)
WIDE_EFFECTIVE_SEEDS = tuple(
    ACTUAL_EFFECTIVE_SEED + 104729 * index for index in WIDE_INDICES
)
PARENT_PAIRS = 32
METRIC_KEYS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)
CURRENT_CANDIDATE = sub._e549_owned_exact1024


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
        raise RuntimeError(
            f"wrong GPU3 UUID: expected {EXPECTED_GPU3_UUID}, got {uuid}"
        )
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
            foreign.append(
                {"pid": int(fields[0]), "used_memory_mib": fields[2]}
            )
    if foreign:
        raise RuntimeError(f"foreign processes on GPU3: {foreign}")

    tree = ast.parse(Path(__file__).read_text())
    stream_calls = [
        ast.unparse(node.func)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("torch.cuda.Stream", "torch.cuda.stream")
    ]
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
        "cuda_stream_call_sites": stream_calls,
        "no_secondary_stream": not stream_calls,
    }


def schedule_audit() -> dict:
    candidate_source = inspect.getsource(CURRENT_CANDIDATE)
    control_source = inspect.getsource(e623.candidate)
    return {
        "candidate_has_inplace_gram_scale": "gram.mul_(-0.5)" in candidate_source,
        "candidate_has_inplace_diagonal_affine": (
            "gram.diagonal(dim1=-2, dim2=-1).add_(1.5)" in candidate_source
        ),
        "candidate_has_two_post_steps": "for _ in range(2):" in candidate_source,
        "candidate_has_no_identity_tensor": "torch.eye(1024" not in candidate_source,
        "control_has_identity_form": (
            "vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)"
            in control_source
        ),
        "both_schedules": {"pre": 0, "post": 2},
    }


@torch.no_grad()
def control_exact(matrix: torch.Tensor):
    return e623.candidate(matrix, 0, 2)


@contextlib.contextmanager
def exact_variant(candidate: bool):
    sub._e549_owned_exact1024 = (
        CURRENT_CANDIDATE if candidate else control_exact
    )
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = CURRENT_CANDIDATE


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with exact_variant(candidate):
        return sub.custom_kernel(matrix)


def parse_metrics(message: str) -> dict[str, float]:
    metrics = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match:
            metrics[key] = float(match.group(1))
    if not metrics:
        failed = re.search(r"scaled=([0-9.eE+-]+)", message)
        if failed:
            value = float(failed.group(1))
            if message.startswith("A @ Q - Q @ diag(L)"):
                metrics["scaled_eigen_residual"] = value
            elif message.startswith("Q is not orthogonal enough"):
                metrics["scaled_orthogonality_residual"] = value
            elif message.startswith("Q @ diag(L) @ Q.T"):
                metrics["scaled_reconstruction_residual"] = value
    return metrics


@torch.no_grad()
def output_audit(matrix: torch.Tensor, function) -> dict:
    try:
        vectors, values = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, (vectors, values))
        result = {
            "checker": checker,
            "metrics": parse_metrics(checker[1]),
            "vector_nan_count": int(torch.isnan(vectors).sum().item()),
            "value_nan_count": int(torch.isnan(values).sum().item()),
            "vector_inf_count": int(torch.isinf(vectors).sum().item()),
            "value_inf_count": int(torch.isinf(values).sum().item()),
        }
        result["all_finite"] = not any(
            result[key]
            for key in (
                "vector_nan_count",
                "value_nan_count",
                "vector_inf_count",
                "value_inf_count",
            )
        )
        del vectors, values
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "checker": [False, repr(error)],
            "metrics": {},
            "vector_nan_count": None,
            "value_nan_count": None,
            "vector_inf_count": None,
            "value_inf_count": None,
            "all_finite": False,
        }


def update_worst(worst: dict, scope: str, variant: str, row: dict) -> None:
    for metric, value in row["metrics"].items():
        key = f"{scope}.{variant}.{metric}"
        if key not in worst or value > worst[key]["value"]:
            worst[key] = {"value": value}


@torch.no_grad()
def wide_audit() -> tuple[list[dict], dict, bool]:
    rows = []
    worst = {}
    all_pass = True
    for index, seed in zip(WIDE_INDICES, WIDE_EFFECTIVE_SEEDS):
        data = generate_input(60, 1024, 2, seed, "mixed")
        exact = data[exact_mask(data)].contiguous()
        raw = {
            "control_identity": output_audit(
                exact, lambda exact=exact: control_exact(exact)
            ),
            "candidate_inplace": output_audit(
                exact, lambda exact=exact: CURRENT_CANDIDATE(exact)
            ),
        }
        full = {
            "control_identity": output_audit(
                data, lambda data=data: parent(data, False)
            ),
            "candidate_inplace": output_audit(
                data, lambda data=data: parent(data, True)
            ),
        }
        rows.append(
            {
                "wide_index": index,
                "effective_seed": seed,
                "exact_count": int(exact.shape[0]),
                "raw_exact": raw,
                "full_parent": full,
            }
        )
        for scope, section in (("raw", raw), ("parent", full)):
            for variant, result in section.items():
                update_worst(worst, scope, variant, result)
                all_pass &= bool(
                    result["checker"][0] and result["all_finite"]
                )
        print(
            f"wide index={index} seed={seed} exact={exact.shape[0]} "
            f"raw_control={raw['control_identity']['checker'][0]} "
            f"raw_candidate={raw['candidate_inplace']['checker'][0]} "
            f"parent_control={full['control_identity']['checker'][0]} "
            f"parent_candidate={full['candidate_inplace']['checker'][0]} "
            f"finite={all(r['all_finite'] for r in (*raw.values(), *full.values()))}",
            flush=True,
        )
        del exact, data
        require_hash(f"wide_{index}")
    return rows, worst, all_pass


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def parent_pairs(data: torch.Tensor) -> dict:
    for candidate in (False, True, True, False):
        output = parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"control_identity": [], "candidate_inplace": []}
    savings = []
    for pair_index in range(PARENT_PAIRS):
        arms = (
            (("control_identity", False), ("candidate_inplace", True))
            if pair_index % 2 == 0
            else (("candidate_inplace", True), ("control_identity", False))
        )
        row = {}
        for name, candidate in arms:
            row[name] = timed_once(
                lambda candidate=candidate: parent(data, candidate)
            )
            samples[name].append(row[name])
        saving = row["control_identity"] - row["candidate_inplace"]
        savings.append(saving)
        print(
            f"parent pair={pair_index + 1:02d}/{PARENT_PAIRS} "
            f"control={row['control_identity']:.6f} "
            f"candidate={row['candidate_inplace']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    control = statistics.median(samples["control_identity"])
    candidate = statistics.median(samples["candidate_inplace"])
    paired = statistics.median(savings)
    return {
        "pairs": PARENT_PAIRS,
        "control_median_ms": control,
        "candidate_median_ms": candidate,
        "independent_saving_ms": control - candidate,
        "paired_saving_median_ms": paired,
        "paired_improvement_fraction": paired / control,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "control_samples_ms": samples["control_identity"],
        "candidate_samples_ms": samples["candidate_inplace"],
        "paired_savings_ms": savings,
    }


def primary_evidence() -> dict:
    raw = PRIMARY_EVIDENCE.read_bytes()
    text = raw.decode()
    rotation_passes = len(
        re.findall(r"rotation=.*?check=\(True,", text)
    )
    parent = re.search(
        r"parent_paired=.*?'saving': ([0-9.eE+-]+).*?'wins': ([0-9]+)",
        text,
    )
    return {
        "path": str(PRIMARY_EVIDENCE.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "rotation_pass_count": rotation_passes,
        "parent24_paired_saving_ms": (
            float(parent.group(1)) if parent else None
        ),
        "parent24_candidate_faster_pairs": (
            int(parent.group(2)) if parent else None
        ),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    schedule = schedule_audit()
    if not all(
        value for key, value in schedule.items() if key != "both_schedules"
    ):
        raise RuntimeError(f"schedule audit failed: {schedule}")
    rows, worst, wide_pass = wide_audit()

    actual = generate_input(60, 1024, 2, ACTUAL_EFFECTIVE_SEED, "mixed")
    actual_checks = {
        "control_identity": output_audit(
            actual, lambda: parent(actual, False)
        ),
        "candidate_inplace": output_audit(
            actual, lambda: parent(actual, True)
        ),
    }
    actual_pass = all(
        row["checker"][0] and row["all_finite"]
        for row in actual_checks.values()
    )
    timing = parent_pairs(actual)
    require_hash("after_parent32")

    primary = primary_evidence()
    primary_pass = bool(
        primary["rotation_pass_count"] == 4
        and primary["parent24_candidate_faster_pairs"] == 24
    )
    timing_pass = bool(
        timing["paired_saving_median_ms"] >= 0.3
        and timing["candidate_faster_pairs"] >= 24
    )
    environment_after = environment_audit()
    promote = bool(wide_pass and actual_pass and primary_pass and timing_pass)
    result = {
        "experiment": "E627_inplace_post_polar_GPU3_audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "schedule_audit": schedule,
        "wide_seed_semantics": {
            "source": "E623 wide sequence",
            "indices": list(WIDE_INDICES),
            "effective_seeds": list(WIDE_EFFECTIVE_SEEDS),
            "raw_exact_and_full_parent_per_seed": True,
        },
        "wide_seeds": rows,
        "worst_scaled_scores": worst,
        "wide_all_checks_pass_no_nan_inf": wide_pass,
        "actual_checks": actual_checks,
        "primary_actual_four_rotations_parent24_evidence": primary,
        "parent32_timing": timing,
        "gates": {
            "four_wide_raw_and_parent_all_pass_no_nan_inf": wide_pass,
            "actual_control_candidate_pass_no_nan_inf": actual_pass,
            "primary_actual_four_rotations_parent24_pass": primary_pass,
            "parent32_paired_saving_ge_0.3ms": (
                timing["paired_saving_median_ms"] >= 0.3
            ),
            "parent32_candidate_faster_ge_24_of_32": (
                timing["candidate_faster_pairs"] >= 24
            ),
        },
        "decision": "PROMOTE" if promote else "RESTORE_B143_POLAR_FORM",
    }
    require_hash("finish")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
