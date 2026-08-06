"""Formal audit of deleting E083 split320's first low-range CQR.

The candidate keeps all three P^4 range applications.  It omits only the CQR
after the first application, then retains checkpoint-1 half2 CQR and the final
checkpoint-2 FP32 CQR.  Sign iteration, Householder complement, both child
solves, coupling correction, boundary repair, inner Newton, Rayleigh values,
outer complete QR and outer Newton are unchanged.

Research-only monkey patch; no production edit and no auxiliary CUDA stream.
"""

from __future__ import annotations

import contextlib
import hashlib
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
from research.bw491_dense512_checkpoint_complement_screen import candidate_split
from utils import clear_l2_cache


EXPECTED_HASH = "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
RESULT_PATH = ROOT / "results/bw492_dense512_skip_first_cqr_audit.json"
EXPERIMENT = "BW492_dense512_skip_first_cqr_audit"
CANDIDATE_DESCRIPTION = (
    "keep three P^4 applications; delete only checkpoint-0 CQR; "
    "retain checkpoint-1 half2 CQR and checkpoint-2 FP32 CQR"
)
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL = sub._e083_split320


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def foreign_processes(uuid: str):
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
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@torch.no_grad()
def candidate(projected: torch.Tensor):
    return candidate_split(
        projected,
        checkpoint_mode="skip_first",
        complement_mode="householder",
    )


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e083_split320 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "dense",
    )


def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_projected(data: torch.Tensor):
    captured = {}

    def wrapper(projected):
        captured["projected"] = projected.detach().clone()
        return ORIGINAL(projected)

    with patched(False):
        sub._e083_split320 = wrapper
        try:
            output = sub.custom_kernel(data)
            del output
        finally:
            sub._e083_split320 = ORIGINAL
    torch.cuda.synchronize()
    if "projected" not in captured:
        raise RuntimeError("dense512 did not reach E083 split320")
    return captured["projected"]


def elapsed(function):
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


def paired(functions, pairs: int):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"pair={pair + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} "
            f"cand={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "paired_saving_median_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def checker(data: torch.Tensor, enabled: bool):
    try:
        output = parent(data, enabled)
        torch.cuda.synchronize()
        good, message = check_implementation(data, output)
        del output
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        torch.cuda.synchronize()
        return {"passed": False, "message": "raised", "error": repr(error)}


@torch.no_grad()
def direct_difference(projected: torch.Tensor):
    production = ORIGINAL(projected)
    trial = candidate(projected)
    torch.cuda.synchronize()
    result = {
        "vector_max_abs": float((production[0] - trial[0]).abs().amax().item()),
        "value_max_abs": float((production[1] - trial[1]).abs().amax().item()),
        "vector_bitwise_equal": bool(torch.equal(production[0], trial[0])),
        "value_bitwise_equal": bool(torch.equal(production[1], trial[1])),
        "candidate_nonfinite_vectors": int(
            (~torch.isfinite(trial[0])).sum().item()
        ),
        "candidate_nonfinite_values": int(
            (~torch.isfinite(trial[1])).sum().item()
        ),
    }
    del production, trial
    return result


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("audit must use the default CUDA stream")
    properties = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(properties.uuid))
    if outsiders:
        raise RuntimeError(f"assigned GPU is not exclusive: {outsiders}")

    actual = matrix_for(DECLARED_SEED)
    projected = capture_projected(actual)
    raw_difference = direct_difference(projected)
    stage = paired(
        {
            "production": lambda: ORIGINAL(projected),
            "candidate": lambda: candidate(projected),
        },
        STAGE_PAIRS,
    )

    checks = {
        "actual_production": checker(actual, False),
        "actual_candidate": checker(actual, True),
    }
    for rotation in ROTATIONS:
        declared = _combine(DECLARED_SEED, rotation)
        rotated = matrix_for(declared)
        checks[f"rotation_{rotation}_production"] = checker(rotated, False)
        checks[f"rotation_{rotation}_candidate"] = checker(rotated, True)
        del rotated
        print(
            f"rotation={rotation} "
            f"prod={checks[f'rotation_{rotation}_production']} "
            f"cand={checks[f'rotation_{rotation}_candidate']}",
            flush=True,
        )

    all_candidates_pass = all(
        row["passed"]
        for name, row in checks.items()
        if name.endswith("candidate")
    )
    stage_gate = stage["paired_saving_median_ms"] >= 0.5
    parent_result = None
    if all_candidates_pass and stage_gate:
        parent_result = paired(
            {
                "production": lambda: parent(actual, False),
                "candidate": lambda: parent(actual, True),
            },
            PARENT_PAIRS,
        )

    result = {
        "experiment": EXPERIMENT,
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": properties.name,
            "uuid": str(properties.uuid),
            "default_stream_verified": True,
        },
        "candidate": CANDIDATE_DESCRIPTION,
        "actual_shape": list(actual.shape),
        "projected_shape": list(projected.shape),
        "raw_difference": raw_difference,
        "stage24": stage,
        "checks": checks,
        "all_candidate_checks_pass": all_candidates_pass,
        "stage_gate_0_5ms": stage_gate,
        "parent32": parent_result,
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
