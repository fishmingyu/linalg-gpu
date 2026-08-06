"""Independent GPU3 wide-seed audit of E623's 0-pre/2-post polar schedule.

The frozen b143 source already contains the candidate.  This harness rebuilds
the former 2-pre/2-post exact core as the production control, exercises twelve
additional full mixed1024 seeds and each raw exact subgroup, then runs an
independent 32-pair full parent A/B.  No submission source or CUDA stream is
created.
"""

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
    "b1430d2f008f87e4001a207d3de4674ab648c4580322708f0cb6e62a735900fb"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e623_polar_schedule_gpu3_wide_audit.json"
PRIMARY_EVIDENCE = ROOT / "results/e623_mixed1024_polar_schedule_parent.txt"
ACTUAL_EFFECTIVE_SEED = 770044
EXTRA_EFFECTIVE_SEEDS = tuple(
    ACTUAL_EFFECTIVE_SEED + 104729 * index for index in range(1, 13)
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
    local_source = Path(__file__).read_text()
    candidate_source = inspect.getsource(CURRENT_CANDIDATE)
    local_tree = ast.parse(local_source)
    local_stream_calls = [
        ast.unparse(node.func)
        for node in ast.walk(local_tree)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("torch.cuda.Stream", "torch.cuda.stream")
    ]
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
        raise RuntimeError(f"foreign processes on physical GPU3: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
        "audit_constructs_cuda_stream": bool(local_stream_calls),
        "audit_cuda_stream_call_sites": local_stream_calls,
        "candidate_constructs_cuda_stream": (
            "torch.cuda.Stream(" in candidate_source
            or "torch.cuda.stream(" in candidate_source
        ),
    }


def integrated_schedule_audit() -> dict:
    source = inspect.getsource(CURRENT_CANDIDATE)
    replay = source.index("vectors = _e549_sparse_wy1024_replay(")
    post = source.index("for _ in range(2):", replay)
    before_replay = source[:replay]
    return {
        "candidate_is_current_integrated_function": True,
        "replay_found": replay >= 0,
        "post_two_loop_found": post > replay,
        "pre_two_loop_absent": "for _ in range(2):" not in before_replay,
        "control_schedule": {"pre": 2, "post": 2},
        "candidate_schedule": {"pre": 0, "post": 2},
    }


@torch.no_grad()
def control_exact(matrix: torch.Tensor):
    return e623.candidate(matrix, 2, 2)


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
        if match is not None:
            metrics[key] = float(match.group(1))
    if not metrics:
        failed = re.search(r"scaled=([0-9.eE+-]+)", message)
        if failed is not None:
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
        output = function()
        torch.cuda.synchronize()
        check = check_implementation(matrix, output)
        vectors, values = output
        row = {
            "checker": check,
            "metrics": parse_metrics(check[1]),
            "vector_nan_count": int(torch.isnan(vectors).sum().item()),
            "value_nan_count": int(torch.isnan(values).sum().item()),
            "vector_inf_count": int(torch.isinf(vectors).sum().item()),
            "value_inf_count": int(torch.isinf(values).sum().item()),
        }
        row["all_finite"] = not any(
            row[key]
            for key in (
                "vector_nan_count",
                "value_nan_count",
                "vector_inf_count",
                "value_inf_count",
            )
        )
        del output
        return row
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
        current = worst.get(key)
        if current is None or value > current["value"]:
            worst[key] = {"value": value}


@torch.no_grad()
def wide_seed_audit() -> tuple[list[dict], dict, bool]:
    rows = []
    worst = {}
    all_pass = True
    for index, effective_seed in enumerate(EXTRA_EFFECTIVE_SEEDS, start=1):
        data = generate_input(60, 1024, 2, effective_seed, "mixed")
        mask = exact_mask(data)
        exact = data[mask].contiguous()
        raw = {
            "production": output_audit(
                exact, lambda exact=exact: control_exact(exact)
            ),
            "candidate": output_audit(
                exact, lambda exact=exact: CURRENT_CANDIDATE(exact)
            ),
        }
        full = {
            "production": output_audit(
                data, lambda data=data: parent(data, False)
            ),
            "candidate": output_audit(
                data, lambda data=data: parent(data, True)
            ),
        }
        row = {
            "index": index,
            "effective_seed": effective_seed,
            "full_batch": int(data.shape[0]),
            "exact_count": int(exact.shape[0]),
            "raw_exact": raw,
            "full_parent": full,
        }
        rows.append(row)
        for scope, section in (("raw", raw), ("parent", full)):
            for variant, result in section.items():
                update_worst(worst, scope, variant, result)
                all_pass &= bool(
                    result["checker"][0] and result["all_finite"]
                )
        print(
            f"wide seed={effective_seed} exact={exact.shape[0]} "
            f"raw_prod={raw['production']['checker'][0]} "
            f"raw_cand={raw['candidate']['checker'][0]} "
            f"parent_prod={full['production']['checker'][0]} "
            f"parent_cand={full['candidate']['checker'][0]} "
            f"finite={all(result['all_finite'] for result in (*raw.values(), *full.values()))}",
            flush=True,
        )
        del exact, data
        require_hash(f"wide_seed_{effective_seed}")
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
    for enabled in (False, True, True, False):
        output = parent(data, enabled)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(PARENT_PAIRS):
        arms = (
            (("production", False), ("candidate", True))
            if pair_index % 2 == 0
            else (("candidate", True), ("production", False))
        )
        row = {}
        for name, enabled in arms:
            row[name] = timed_once(
                lambda enabled=enabled: parent(data, enabled)
            )
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"parent pair={pair_index + 1:02d}/{PARENT_PAIRS} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    paired = statistics.median(savings)
    return {
        "pairs": PARENT_PAIRS,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "independent_saving_ms": production - candidate,
        "paired_saving_median_ms": paired,
        "paired_improvement_fraction": paired / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def primary_evidence_record() -> dict:
    raw = PRIMARY_EVIDENCE.read_bytes()
    text = raw.decode()
    rotations = re.findall(r"parent_rotation=.*?check=\(True,", text)
    paired_match = re.search(
        r"parent_paired=.*?'paired_saving': ([0-9.eE+-]+).*?"
        r"'candidate_faster': ([0-9]+)",
        text,
    )
    return {
        "path": str(PRIMARY_EVIDENCE.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "parent_rotation_pass_count": len(rotations),
        "parent24_paired_saving_ms": (
            float(paired_match.group(1)) if paired_match else None
        ),
        "parent24_candidate_faster_pairs": (
            int(paired_match.group(2)) if paired_match else None
        ),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    schedule = integrated_schedule_audit()
    if not all(
        schedule[key]
        for key in (
            "replay_found",
            "post_two_loop_found",
            "pre_two_loop_absent",
        )
    ):
        raise RuntimeError(f"integrated schedule audit failed: {schedule}")

    wide_rows, worst, wide_pass = wide_seed_audit()
    actual = generate_input(60, 1024, 2, ACTUAL_EFFECTIVE_SEED, "mixed")
    actual_checks = {
        "production": output_audit(
            actual, lambda: parent(actual, False)
        ),
        "candidate": output_audit(
            actual, lambda: parent(actual, True)
        ),
    }
    actual_pass = all(
        row["checker"][0] and row["all_finite"]
        for row in actual_checks.values()
    )
    timing = parent_pairs(actual)
    require_hash("after_parent32")

    primary = primary_evidence_record()
    primary_pass = bool(
        primary["parent_rotation_pass_count"] == 4
        and primary["parent24_candidate_faster_pairs"] == 24
    )
    timing_gate = bool(
        timing["paired_improvement_fraction"] >= 0.005
        and timing["candidate_faster_pairs"] >= 24
    )
    environment_after = environment_audit()
    promote = bool(
        wide_pass and actual_pass and primary_pass and timing_gate
    )
    result = {
        "experiment": "E623_polar_schedule_GPU3_wide_audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "no_secondary_stream": bool(
            environment_before["default_stream_verified"]
            and environment_after["default_stream_verified"]
            and not environment_before["audit_constructs_cuda_stream"]
            and not environment_before["candidate_constructs_cuda_stream"]
        ),
        "schedule_audit": schedule,
        "wide_seed_semantics": {
            "source": "E549 40-seed exact-core sequence",
            "formula": "effective_seed = 770044 + 104729 * index",
            "indices": list(range(1, 13)),
            "effective_seeds": list(EXTRA_EFFECTIVE_SEEDS),
            "each_seed_checks_full_mixed_and_raw_exact": True,
        },
        "wide_seeds": wide_rows,
        "worst_scaled_scores": worst,
        "wide_seed_all_production_candidate_checks_and_finite": wide_pass,
        "actual_effective_seed": ACTUAL_EFFECTIVE_SEED,
        "actual_checks": actual_checks,
        "primary_actual_four_rotations_parent24_evidence": primary,
        "parent32_timing": timing,
        "gates": {
            "wide_12_full_and_raw_all_pass_no_nan_inf": wide_pass,
            "actual_production_candidate_pass_no_nan_inf": actual_pass,
            "primary_four_rotations_and_parent24_pass": primary_pass,
            "parent32_paired_improvement_ge_0.5pct": (
                timing["paired_improvement_fraction"] >= 0.005
            ),
            "parent32_candidate_faster_ge_24_of_32": (
                timing["candidate_faster_pairs"] >= 24
            ),
        },
        "decision": "PROMOTE" if promote else "REJECT",
    }
    require_hash("finish")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
