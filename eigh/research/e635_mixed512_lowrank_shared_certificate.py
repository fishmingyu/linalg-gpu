"""Share positive384 Rayleigh repair with the outer lowrank certificate.

The positive solver already forms the complete Rayleigh matrix, ranks its
off-diagonal error, and repairs the worst sixteen columns.  This research-only
candidate treats that as the authoritative positive-subspace checkpoint and
deletes the later selected-window residual certificate.  The nullspace basis,
all root/child splits, global Newton step, values, and routing are unchanged.

Timing uses synchronized wall clock only.  No CUDA stream or timing-event API
is constructed, and ``submission.py`` is never edited.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = (
    "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e635_mixed512_lowrank_shared_certificate.json"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
PARENT_RUN_STAGE_ESTIMATE_MS = 0.50
PARENT_PROMOTION_SAVING_MS = 0.50
ORIGINAL_LOW = sub._e212_mixed_lowrank512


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
    forbidden_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in (
            "torch.cuda.Stream",
            "torch.cuda.stream",
            "torch.cuda.Event",
        ):
            forbidden_calls.append(name)
    if forbidden_calls:
        raise RuntimeError(f"forbidden CUDA API calls: {forbidden_calls}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
        "forbidden_cuda_api_calls": forbidden_calls,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL_LOW)
    source = source.replace(
        "def _e212_mixed_lowrank512(",
        "def e635_mixed_lowrank512(",
        1,
    )
    old = '''        return _certify_eigh_output(
            data,
            vectors,
            values,
            windows=(
                (1, 4, -8, 8),
                (7, 16, -4, 4),
                (5, 8, -8, 8),
                (13, 16, -4, 4),
                (1, 1, -40, 0),
            ),
            eigen_margin=0.90,
        )'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank certificate return block changed")
    source = source.replace(old, "        return vectors, values", 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["e635_mixed_lowrank512"]


CANDIDATE_LOW = build_candidate()


@contextlib.contextmanager
def low_variant(candidate: bool):
    sub._e212_mixed_lowrank512 = CANDIDATE_LOW if candidate else ORIGINAL_LOW
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


@torch.no_grad()
def stage(matrix: torch.Tensor, candidate: bool):
    return (CANDIDATE_LOW if candidate else ORIGINAL_LOW)(matrix)


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with low_variant(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


def lowrank_group(matrix: torch.Tensor):
    mask = sub.mixed_profile_masks(matrix)["lowrank"]
    return matrix[mask].contiguous(), int(mask.sum().item())


def timed_once(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - begin) * 1000.0
    del output
    return elapsed


@torch.no_grad()
def median_timing(function, repeats: int = 7) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [timed_once(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def alternating_pairs(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def output_check(function, matrix: torch.Tensor) -> dict:
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        result = {"checker": checker, "all_finite": finite}
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "checker": [False, repr(error)],
            "all_finite": False,
        }


@torch.no_grad()
def capture_phase_inputs(lowrank: torch.Tensor):
    names = (
        "_e212_mixed_positive384_eigh",
        "_e212_mixed_lowrank_root_split",
        "_e212_mixed_lowrank_child_split",
        "_e204_rankdef_n96_eigh",
        "_certify_eigh_output",
    )
    originals = {name: getattr(sub, name) for name in names}
    captured = {}
    for name, original in originals.items():
        def wrapper(*args, __name=name, __original=original, **kwargs):
            if __name not in captured:
                captured[__name] = (args, kwargs)
            return __original(*args, **kwargs)
        setattr(sub, name, wrapper)
    try:
        output = ORIGINAL_LOW(lowrank)
        del output
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    if set(captured) != set(names):
        raise RuntimeError(f"phase capture incomplete: {captured.keys()}")
    return originals, captured


@torch.no_grad()
def phase_profile(lowrank: torch.Tensor) -> dict:
    originals, captured = capture_phase_inputs(lowrank)
    rows = {
        "full_lowrank": median_timing(lambda: ORIGINAL_LOW(lowrank)),
    }
    for name in (
        "_e212_mixed_positive384_eigh",
        "_e212_mixed_lowrank_root_split",
        "_e212_mixed_lowrank_child_split",
        "_e204_rankdef_n96_eigh",
        "_certify_eigh_output",
    ):
        args, kwargs = captured[name]
        rows[name] = median_timing(
            lambda name=name, args=args, kwargs=kwargs: originals[name](
                *args, **kwargs
            )
        )
    return rows


def historical_dedup() -> dict:
    return {
        "root_and_children_already_one_sided": (
            "each split constructs low range and obtains high via "
            "_rankdef_householder_complement"
        ),
        "child_batches_already_pooled": (
            "both n192 root children enter one batch172 child split"
        ),
        "cqr2_current_hash_recheck": {
            "source": "results/e615_lowrank_child_cqr2_recheck.txt",
            "stage_saving_ms": 0.2610,
            "parent_saving_ms": 0.1183,
            "closed_reason": "below 0.2ms micro and far below 0.5ms parent",
        },
        "combined_checkpoint_ablation": {
            "source": "results/e634_lowrank_cqr_schedule.txt",
            "parent_delta_ms": -29.0770,
            "closed_reason": "triggered expensive recovery behavior",
        },
        "child_operator_square1": {
            "source": "results/e575_lowrank512_ablations.txt",
            "closed_reason": "strict eigen residual failure",
        },
        "selected_candidate": (
            "reuse positive384 full Rayleigh/top16 repair checkpoint and "
            "remove only the duplicated outer selected-window certificate"
        ),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    actual = matrix_for(DECLARED_SEED)
    lowrank, lowrank_count = lowrank_group(actual)
    if lowrank_count != 86:
        raise RuntimeError(f"expected actual lowrank86, got {lowrank_count}")

    profile = phase_profile(lowrank)
    require_hash("after_profile")
    stage_checks = {
        "production": output_check(
            lambda: stage(lowrank, False), lowrank
        ),
        "candidate": output_check(
            lambda: stage(lowrank, True), lowrank
        ),
    }
    stage_timing = alternating_pairs(
        lambda: stage(lowrank, False),
        lambda: stage(lowrank, True),
        STAGE_PAIRS,
        "stage",
    )
    require_hash("after_stage24")

    actual_checks = {
        "production": output_check(
            lambda: parent(actual, False), actual
        ),
        "candidate": output_check(
            lambda: parent(actual, True), actual
        ),
    }
    rotations = []
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared)
        local, count = lowrank_group(matrix)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": count,
            "stage_candidate": output_check(
                lambda local=local: stage(local, True), local
            ),
            "parent_production": output_check(
                lambda matrix=matrix: parent(matrix, False), matrix
            ),
            "parent_candidate": output_check(
                lambda matrix=matrix: parent(matrix, True), matrix
            ),
        }
        rotations.append(row)
        print(
            f"rotation={global_seed} count={count} "
            f"stage={row['stage_candidate']['checker'][0]} "
            f"parent={row['parent_candidate']['checker'][0]}",
            flush=True,
        )
        del local, matrix
        require_hash(f"rotation_{global_seed}")

    strict_all = bool(
        stage_checks["candidate"]["checker"][0]
        and stage_checks["candidate"]["all_finite"]
        and all(
            row["checker"][0] and row["all_finite"]
            for row in actual_checks.values()
        )
        and all(
            row["stage_candidate"]["checker"][0]
            and row["stage_candidate"]["all_finite"]
            and row["parent_production"]["checker"][0]
            and row["parent_candidate"]["checker"][0]
            and row["parent_candidate"]["all_finite"]
            for row in rotations
        )
    )
    parent_estimate_gate = bool(
        stage_timing["paired_saving_median_ms"]
        >= PARENT_RUN_STAGE_ESTIMATE_MS
    )
    parent_timing = None
    if strict_all and parent_estimate_gate:
        parent_timing = alternating_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
        require_hash("after_parent32")

    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"]
        >= PARENT_PROMOTION_SAVING_MS
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = (
        "PROMOTE"
        if strict_all and parent_estimate_gate and parent_gate
        else (
            "REJECT_STRICT_FAILURE"
            if not strict_all
            else (
                "REJECT_STAGE_ESTIMATE_BELOW_0.5MS"
                if not parent_estimate_gate
                else "REJECT_PARENT_BELOW_0.5MS"
            )
        )
    )
    environment_after = environment_audit()
    result = {
        "experiment": "E635_mixed512_lowrank_shared_certificate",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "timing_method": (
            "time.perf_counter with default-stream synchronize before/after; "
            "no CUDA stream or timing-event object"
        ),
        "historical_dedup": historical_dedup(),
        "actual": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": benchmark_input_seed(DECLARED_SEED),
            "lowrank_count": lowrank_count,
        },
        "phase_profile": profile,
        "candidate": {
            "positive384_rayleigh_checkpoint_retained": True,
            "positive384_top16_repair_retained": True,
            "root_child_splits_unchanged": True,
            "nullspace_and_global_newton_unchanged": True,
            "outer_selected_window_certificate_removed": True,
        },
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "actual_checks": actual_checks,
        "rotations": rotations,
        "strict_actual_and_four_rotations": strict_all,
        "parent_estimate_gate": {
            "stage_paired_saving_required_ms": PARENT_RUN_STAGE_ESTIMATE_MS,
            "passed": parent_estimate_gate,
        },
        "parent_timing": parent_timing,
        "parent_gate": {
            "paired_saving_required_ms": PARENT_PROMOTION_SAVING_MS,
            "candidate_faster_pairs_required": 24,
            "passed": parent_gate,
        },
        "decision": decision,
    }
    require_hash("finish")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
