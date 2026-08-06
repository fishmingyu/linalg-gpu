"""Replace E484's separately iterated high complement with active complete QR."""

from __future__ import annotations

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
    "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
)
EXPECTED_GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e670_mixed512_spectrum_complete_qr.json"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
PARENT_GATE_MS = 0.80
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre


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
        raise RuntimeError(f"foreign process on GPU3: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL_PRE)
    source = source.replace(
        "def _e484_mixed_spectrum_pre(",
        "def _e670_mixed_spectrum_pre(",
        1,
    )
    old = '''        high_operator = eye - operator
        high_indices = high_operator.diagonal(
            dim1=-2, dim2=-1
        ).topk(rank, dim=-1).indices
        high = high_operator.gather(
            2, high_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        high = _e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
        high -= low @ (low.mT @ high)
        torch.set_float32_matmul_precision("high")
        high = _e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        # Reapply the complementary projector after the low range has
        # converged.  Column normalization is sufficient here; a second high
        # CQR improves neither the checker margin nor the selected subspace.
        high = high_operator @ high
        high -= low @ (low.mT @ high)
        high = normalize_columns_(high)

        basis = torch.cat((low, high), dim=-1)
'''
    new = '''        # The converged low range is already authoritative.  One active
        # complete Householder QR returns the same low span and an orthogonal
        # high complement together, eliminating the independent high seed,
        # two high CQR checkpoints, and three low/high projection waves.
        basis = mixed_qr_active(
            low.contiguous(), complete=True, module=None
        )
        low = basis[:, :, :rank]
        high = basis[:, :, rank:]
'''
    if source.count(old) != 1:
        raise RuntimeError("spectrum high-complement anchor changed")
    source = source.replace(old, new, 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["_e670_mixed_spectrum_pre"]


CANDIDATE_PRE = build_candidate()


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e484_mixed_spectrum_pre = CANDIDATE_PRE if candidate else ORIGINAL_PRE
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def stage(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub._e211_mixed_spectrum512(matrix)


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(global_seed=None):
    declared = (
        DECLARED_SEED
        if global_seed is None
        else _combine(DECLARED_SEED, global_seed)
    )
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


def spectrum_group(data: torch.Tensor):
    mask = sub.mixed_profile_masks(data)["spectrum"]
    return data[mask].contiguous(), int(mask.sum().item())


def route_counts(data: torch.Tensor) -> list[int]:
    _, stats = sub._e154_fused_n512_route(data)
    ids = torch.empty(data.shape[0], device=data.device, dtype=torch.int32)
    counts = torch.zeros(9, device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        ids,
        counts,
        batch=data.shape[0],
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return [int(value) for value in counts.cpu().tolist()]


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
def alternating_pairs(production, candidate, pairs, label):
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
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
        require_hash(f"{label}_{index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_median = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_median,
        "paired_improvement_fraction": paired_median / production_median,
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def output_check(function, matrix):
    try:
        output = function()
        torch.cuda.synchronize()
        checker = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        )
        del output
        return {"checker": checker, "all_finite": finite}
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "all_finite": False}


def passed(result):
    return bool(result["checker"][0] and result["all_finite"])


def history_and_profile(counts):
    return {
        "route_names": [
            "lowrank", "unknown", "spectrum", "band", "dense",
            "repeated", "clustered", "psd", "rowscale",
        ],
        "route_counts": counts,
        "fresh_nested_profile_ms": {
            "total_instrumented": 55.603775,
            "scheduler_inclusive": 54.8482,
            "band_owned_exact": 11.8077,
            "lowrank": 12.2739,
            "dense_psd_unified": 10.6819,
            "repeated": 4.9127,
            "clustered": 3.0849,
            "pooled_spectrum_rowscale_n256_leaf": 2.0408,
            "spectrum_five_cqr_sum": 3.266,
        },
        "already_pooled": {
            "dense_psd": 331,
            "spectrum_leaves_plus_rowscale": 146,
        },
        "historical_closed": {
            "spectrum_cqr_deletion": "strict failure (BW486)",
            "lowrank_complete_qr": "stage regression (E653/E654)",
            "n320_retile": "no route win (BW488/BW539)",
            "exact_symmetric_update": "parent only 0.181ms (E662)",
        },
        "candidate_removed_waves": (
            "high coordinate topk/gather, two high CQRs, two highest-precision "
            "low projections plus final high projection/operator/normalize"
        ),
        "candidate_retained": (
            "19 sign steps, operator powers, three serial low CQR convergence "
            "checkpoints, n256 leaves, post Newton/Rayleigh"
        ),
        "new_fallback": False,
    }


@torch.no_grad()
def main():
    require_hash("start")
    environment_before = environment_audit()
    actual = matrix_for()
    counts = route_counts(actual)
    spectrum, count = spectrum_group(actual)
    if count != 52 or counts != [86, 0, 52, 51, 248, 43, 35, 83, 42]:
        raise RuntimeError(f"unexpected current route counts: {counts}")

    actual_checks = {
        "stage_production": output_check(lambda: stage(spectrum, False), spectrum),
        "stage_candidate": output_check(lambda: stage(spectrum, True), spectrum),
        "parent_production": output_check(lambda: parent(actual, False), actual),
        "parent_candidate": output_check(lambda: parent(actual, True), actual),
    }
    strict = all(passed(result) for result in actual_checks.values())
    rotations = []
    if strict:
        for global_seed in ROTATIONS:
            matrix = matrix_for(global_seed)
            local, local_count = spectrum_group(matrix)
            row = {
                "global_seed": global_seed,
                "spectrum_count": local_count,
                "stage_candidate": output_check(
                    lambda local=local: stage(local, True), local
                ),
                "parent_candidate": output_check(
                    lambda matrix=matrix: parent(matrix, True), matrix
                ),
            }
            row["passed"] = bool(
                passed(row["stage_candidate"])
                and passed(row["parent_candidate"])
            )
            rotations.append(row)
            strict &= row["passed"]
            print(
                f"rotation={global_seed} spectrum={local_count} "
                f"stage={passed(row['stage_candidate'])} "
                f"parent={passed(row['parent_candidate'])}",
                flush=True,
            )
            del matrix, local
            require_hash(f"rotation_{global_seed}")
            if not row["passed"]:
                break

    stage_timing = None
    parent_timing = None
    if strict and len(rotations) == len(ROTATIONS):
        stage_timing = alternating_pairs(
            lambda: stage(spectrum, False),
            lambda: stage(spectrum, True),
            STAGE_PAIRS,
            "stage",
        )
        # A structural candidate must project at least 1 ms before paying for
        # the expensive parent campaign.
        if stage_timing["paired_saving_median_ms"] >= 1.0:
            parent_timing = alternating_pairs(
                lambda: parent(actual, False),
                lambda: parent(actual, True),
                PARENT_PAIRS,
                "parent",
            )

    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = (
        "GO"
        if strict and parent_gate
        else (
            "REJECT_STRICT"
            if not strict
            else (
                "NO_GO_STAGE_BELOW_1MS"
                if stage_timing is not None
                and stage_timing["paired_saving_median_ms"] < 1.0
                else "NO_GO_PARENT_BELOW_0.8MS"
            )
        )
    )
    require_hash("finish")
    result = {
        "experiment": "E670_mixed512_spectrum_complete_qr",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_audit(),
        "history_and_profile": history_and_profile(counts),
        "actual_checks": actual_checks,
        "rotations": rotations,
        "strict_actual_and_four_rotations": strict,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "parent_gate": {
            "required_saving_ms": PARENT_GATE_MS,
            "required_wins": 24,
            "passed": parent_gate,
        },
        "decision": decision,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT", flush=True)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
