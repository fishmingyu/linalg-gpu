"""Selective outer certification from existing positive384 repair signals.

The candidate does not add a large GEMM.  It converts the already-computed
positive384 Rayleigh row energy, local top16 block, and local rotation into a
per-row low-tail risk score.  Only risk rows run the original outer
``_certify_eigh_output``.  Production source is never edited.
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
    "86ca4729dbf546096fe12cd5c2fb39126c0cb4c96c8d80298a7e81739eed2b00"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e635_mixed512_selective_certificate.json"
DECLARED_SEED = 770001
TARGETED = (
    ("actual", None),
    ("rotation17", 17),
    ("rotation5907", 5907),
    ("rotation99173", 99173),
    ("rotation20260703", 20260703),
    ("robustness_seed1", 1),
)
# Sixteen additional seeds after the targeted proof.  Seed 1 is deliberately
# excluded because it is already the targeted catastrophic counterexample.
CAMPAIGN_SEEDS = (
    0,
    2,
    3,
    7,
    15,
    31,
    255,
    256,
    257,
    65535,
    65536,
    65537,
    1_000_003,
    1_000_000_007,
    2_147_483_647,
    4_294_967_295,
)
PARENT_PAIRS = 32
TOP1_CUT = 2.8e-3
LOCAL_OFFDIAG_CUT = 5.6e-3
ROTATION_MIX_CUT = 6.0e-3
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
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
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
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign processes on GPU3: {foreign}")

    tree = ast.parse(Path(__file__).read_text())
    forbidden = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func)
        if name in ("torch.cuda.Stream", "torch.cuda.stream", "torch.cuda.Event"):
            forbidden.append(name)
    if forbidden:
        raise RuntimeError(f"forbidden CUDA calls: {forbidden}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
        "forbidden_cuda_api_calls": forbidden,
    }


def build_selective_positive():
    source = inspect.getsource(sub._e212_mixed_positive384_eigh)
    source = source.replace(
        "def _e212_mixed_positive384_eigh(",
        "def _e635_selective_positive384_eigh(",
        1,
    )
    old = '''    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(
        16, dim=-1
    ).indices'''
    new = '''    off_diagonal = rayleigh - torch.diag_embed(values)
    row_energy = off_diagonal.square().sum(dim=-1)
    top16 = row_energy.topk(16, dim=-1)
    indices = top16.indices
    scale = values.abs().amax(dim=1).clamp_min(1.0e-30)
    top1_normalized = top16.values[:, 0].sqrt() / scale'''
    if source.count(old) != 1:
        raise RuntimeError("positive row-energy anchor changed")
    source = source.replace(old, new, 1)
    old = '''    local_values, rotation = torch.linalg.eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)'''
    new = '''    local_diagonal = local.diagonal(dim1=-2, dim2=-1)
    local_off_diagonal = local - torch.diag_embed(local_diagonal)
    local_offdiag_normalized = (
        local_off_diagonal.square().sum(dim=(-2, -1)).sqrt() / scale
    )
    local_values, rotation = torch.linalg.eigh(local)
    rotation_mix = (
        1.0 - rotation.abs().amax(dim=1)
    ).amax(dim=1)
    # Catastrophic seed1 is a false-confidence miss: all three internal
    # positive-subspace signals are unusually quiet.  Express their
    # conjunction as one score; score >= 1 is routed to the original outer
    # certificate.  This adds only reductions over existing 384x384/16x16
    # tensors and no matrix multiplication.
    risk_score = torch.minimum(
        TOP1_CUT / top1_normalized.clamp_min(1.0e-30),
        torch.minimum(
            LOCAL_OFFDIAG_CUT
            / local_offdiag_normalized.clamp_min(1.0e-30),
            ROTATION_MIX_CUT / rotation_mix.clamp_min(1.0e-30),
        ),
    )
    vectors.scatter_(2, gather, selected @ rotation)'''
    if source.count(old) != 1:
        raise RuntimeError("positive local-repair anchor changed")
    source = source.replace(old, new, 1)
    old = "    return vectors, values"
    new = "    return vectors, values, risk_score"
    if source.count(old) != 1:
        raise RuntimeError("positive return anchor changed")
    source = source.replace(old, new, 1)
    namespace = {
        "TOP1_CUT": TOP1_CUT,
        "LOCAL_OFFDIAG_CUT": LOCAL_OFFDIAG_CUT,
        "ROTATION_MIX_CUT": ROTATION_MIX_CUT,
    }
    # The function resolves torch helpers in submission's globals.  Publish
    # immutable thresholds there only for this research process.
    sub.TOP1_CUT = TOP1_CUT
    sub.LOCAL_OFFDIAG_CUT = LOCAL_OFFDIAG_CUT
    sub.ROTATION_MIX_CUT = ROTATION_MIX_CUT
    exec(source, sub.__dict__, namespace)
    return namespace["_e635_selective_positive384_eigh"]


SELECTIVE_POSITIVE = build_selective_positive()
sub._e635_selective_positive384_eigh = SELECTIVE_POSITIVE
sub._e635_selective_sink = []
sub._e635_selective_record = True


def build_selective_lowrank():
    source = inspect.getsource(ORIGINAL_LOW)
    source = source.replace(
        "def _e212_mixed_lowrank512(",
        "def _e635_selective_lowrank512(",
        1,
    )
    old = '''        rotation, positive_values = _e212_mixed_positive384_eigh(
            projected
        )'''
    new = '''        rotation, positive_values, risk_score = (
            _e635_selective_positive384_eigh(projected)
        )'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank positive-call anchor changed")
    source = source.replace(old, new, 1)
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
    new = '''        risk = risk_score >= 1.0
        if _e635_selective_record:
            _e635_selective_sink.append(
                (risk.detach().clone(), risk_score.detach().clone())
            )
        if bool(risk.any().item()):
            repaired_vectors, repaired_values = _certify_eigh_output(
                data[risk].contiguous(),
                vectors[risk].contiguous(),
                values[risk].contiguous(),
                windows=(
                    (1, 4, -8, 8),
                    (7, 16, -4, 4),
                    (5, 8, -8, 8),
                    (13, 16, -4, 4),
                    (1, 1, -40, 0),
                ),
                eigen_margin=0.90,
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[risk] = repaired_vectors
            values[risk] = repaired_values
        return vectors, values'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank certificate anchor changed")
    source = source.replace(old, new, 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["_e635_selective_lowrank512"]


SELECTIVE_LOW = build_selective_lowrank()


@contextlib.contextmanager
def low_variant(candidate: bool):
    sub._e212_mixed_lowrank512 = SELECTIVE_LOW if candidate else ORIGINAL_LOW
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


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


@torch.no_grad()
def output_check(function, matrix: torch.Tensor, *, record_risk: bool) -> dict:
    sub._e635_selective_sink.clear()
    sub._e635_selective_record = record_risk
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        result = {"checker": checker, "all_finite": finite}
        if record_risk:
            if len(sub._e635_selective_sink) != 1:
                raise RuntimeError(
                    f"expected one risk record, got {len(sub._e635_selective_sink)}"
                )
            risk, score = sub._e635_selective_sink.pop()
            result.update(
                {
                    "risk_count": int(risk.sum().item()),
                    "safe_count": int((~risk).sum().item()),
                    "risk_indices": [
                        int(item)
                        for item in torch.nonzero(risk)[:, 0].cpu().tolist()
                    ],
                    "risk_score_min": float(score.amin().item()),
                    "risk_score_max": float(score.amax().item()),
                }
            )
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "all_finite": False}
    finally:
        sub._e635_selective_record = True
        sub._e635_selective_sink.clear()


def passed(row: dict) -> bool:
    return bool(row["checker"][0] and row["all_finite"])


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
def alternating_parent32(matrix: torch.Tensor) -> dict:
    sub._e635_selective_record = False
    try:
        production = lambda: parent(matrix, False)
        candidate = lambda: parent(matrix, True)
        for function in (production, candidate, candidate, production):
            output = function()
            del output
        torch.cuda.synchronize()
        samples = {"production": [], "candidate": []}
        savings = []
        for pair_index in range(PARENT_PAIRS):
            arms = (
                (("production", production), ("candidate", candidate))
                if pair_index % 2 == 0
                else (("candidate", candidate), ("production", production))
            )
            local = {}
            for name, function in arms:
                local[name] = timed_once(function)
                samples[name].append(local[name])
            saving = local["production"] - local["candidate"]
            savings.append(saving)
            print(
                f"parent pair={pair_index + 1:02d}/{PARENT_PAIRS} "
                f"production={local['production']:.6f} "
                f"candidate={local['candidate']:.6f} "
                f"saving={saving:+.6f}",
                flush=True,
            )
        production_median = statistics.median(samples["production"])
        candidate_median = statistics.median(samples["candidate"])
        paired_median = statistics.median(savings)
        return {
            "pairs": PARENT_PAIRS,
            "production_median_ms": production_median,
            "candidate_median_ms": candidate_median,
            "independent_saving_ms": production_median - candidate_median,
            "paired_saving_median_ms": paired_median,
            "paired_improvement_fraction": paired_median / production_median,
            "candidate_faster_pairs": sum(item > 0.0 for item in savings),
            "production_samples_ms": samples["production"],
            "candidate_samples_ms": samples["candidate"],
            "paired_savings_ms": savings,
        }
    finally:
        sub._e635_selective_record = True


def write_result(result: dict) -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    require_hash("start")
    environment_before = environment_audit()
    result = {
        "experiment": "E635_mixed512_selective_certificate",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": None,
        "risk_signal": {
            "new_large_gemm": False,
            "top17_rejected_reason": (
                "catastrophic seed1 row top17=0.001754, below 88.4% of "
                "actual+four-rotation safe rows; high-tail threshold cannot catch it"
            ),
            "score": (
                "min(TOP1_CUT/top1, LOCAL_OFFDIAG_CUT/local_offdiag, "
                "ROTATION_MIX_CUT/rotation_mix); risk iff score >= 1"
            ),
            "top1_cut": TOP1_CUT,
            "local_offdiag_cut": LOCAL_OFFDIAG_CUT,
            "rotation_mix_cut": ROTATION_MIX_CUT,
        },
        "targeted": [],
        "targeted_gate_passed": False,
        "campaign": [],
        "campaign_gate_passed": False,
        "parent_timing": None,
        "decision": "RUNNING",
    }
    write_result(result)

    actual_matrix = None
    targeted_gate = True
    seed1_caught = False
    for name, global_seed in TARGETED:
        declared = (
            DECLARED_SEED
            if global_seed is None
            else _combine(DECLARED_SEED, global_seed)
        )
        matrix = matrix_for(declared)
        if name == "actual":
            actual_matrix = matrix
        lowrank, count = lowrank_group(matrix)
        stage_candidate = output_check(
            lambda lowrank=lowrank: SELECTIVE_LOW(lowrank),
            lowrank,
            record_risk=True,
        )
        parent_candidate = output_check(
            lambda matrix=matrix: parent(matrix, True),
            matrix,
            record_risk=True,
        )
        row = {
            "name": name,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": count,
            "stage_candidate": stage_candidate,
            "parent_candidate": parent_candidate,
        }
        if name == "robustness_seed1":
            # The known raw-candidate failure was low-rank index 13.
            row["known_catastrophic_lowrank_index"] = 13
            row["known_catastrophic_caught"] = (
                13 in stage_candidate.get("risk_indices", [])
            )
            seed1_caught = row["known_catastrophic_caught"]
        majority_safe = (
            stage_candidate.get("safe_count", 0) > count / 2
        )
        row["majority_safe"] = majority_safe
        row["passed"] = bool(
            passed(stage_candidate)
            and passed(parent_candidate)
            and majority_safe
        )
        targeted_gate &= row["passed"]
        result["targeted"].append(row)
        result["targeted_gate_passed"] = bool(targeted_gate and seed1_caught)
        result["submission_sha256_after"] = source_hash()
        write_result(result)
        print(
            f"targeted={name} count={count} "
            f"risk={stage_candidate.get('risk_count')} "
            f"stage={passed(stage_candidate)} parent={passed(parent_candidate)} "
            f"majority_safe={majority_safe}",
            flush=True,
        )
        if name != "actual":
            del matrix
        del lowrank
        require_hash(f"targeted_{name}")
        if not row["passed"]:
            result["decision"] = "NO_GO_TARGETED_FAILURE"
            result["environment_after"] = environment_audit()
            write_result(result)
            print("FAILURE_RESULT", json.dumps(row, indent=2), flush=True)
            return

    result["targeted_gate_passed"] = bool(targeted_gate and seed1_caught)
    if not result["targeted_gate_passed"]:
        result["decision"] = "NO_GO_SEED1_NOT_CAUGHT"
        result["environment_after"] = environment_audit()
        write_result(result)
        return

    campaign_gate = True
    for index, global_seed in enumerate(CAMPAIGN_SEEDS, start=1):
        declared = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared)
        lowrank, count = lowrank_group(matrix)
        row = {
            "index": index,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": count,
            "stage_production": output_check(
                lambda lowrank=lowrank: ORIGINAL_LOW(lowrank),
                lowrank,
                record_risk=False,
            ),
            "stage_candidate": output_check(
                lambda lowrank=lowrank: SELECTIVE_LOW(lowrank),
                lowrank,
                record_risk=True,
            ),
            "parent_production": output_check(
                lambda matrix=matrix: parent(matrix, False),
                matrix,
                record_risk=False,
            ),
            "parent_candidate": output_check(
                lambda matrix=matrix: parent(matrix, True),
                matrix,
                record_risk=True,
            ),
        }
        row["passed"] = all(
            passed(row[key])
            for key in (
                "stage_production",
                "stage_candidate",
                "parent_production",
                "parent_candidate",
            )
        )
        campaign_gate &= row["passed"]
        result["campaign"].append(row)
        result["campaign_gate_passed"] = campaign_gate
        result["submission_sha256_after"] = source_hash()
        write_result(result)
        print(
            f"campaign={index:02d}/{len(CAMPAIGN_SEEDS)} seed={global_seed} "
            f"count={count} risk={row['stage_candidate'].get('risk_count')} "
            f"stage={passed(row['stage_candidate'])} "
            f"parent={passed(row['parent_candidate'])}",
            flush=True,
        )
        del lowrank, matrix
        require_hash(f"campaign_{global_seed}")
        if not row["passed"]:
            result["decision"] = "NO_GO_CAMPAIGN_FAILURE"
            result["failed_seed"] = global_seed
            result["environment_after"] = environment_audit()
            write_result(result)
            print("FAILURE_RESULT", json.dumps(row, indent=2), flush=True)
            return

    result["campaign_gate_passed"] = campaign_gate
    result["parent_timing"] = alternating_parent32(actual_matrix)
    require_hash("after_parent32")
    result["decision"] = "PROMOTE" if campaign_gate else "NO_GO"
    result["submission_sha256_after"] = source_hash()
    result["environment_after"] = environment_audit()
    write_result(result)
    print("FINAL_RESULT", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
