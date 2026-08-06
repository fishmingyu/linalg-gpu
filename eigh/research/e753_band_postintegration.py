"""Post-integration audit of the E751 band aggregate-slot repair."""

from __future__ import annotations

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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e748_production_nondeterminism as e748


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770001
COUNTEREXAMPLE = 20260704
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
REPEATS = 12
OUTPUT = ROOT / "results/e753_band_postintegration.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(rotation: int | None) -> tuple[torch.Tensor, int]:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


def indices(mask: torch.Tensor) -> list[int]:
    return [
        int(value)
        for value in torch.nonzero(mask)[:, 0].cpu().tolist()
    ]


def band_diagnostics(
    matrix: torch.Tensor,
    output,
    band_indices: list[int],
) -> dict:
    selector = torch.tensor(band_indices, device=matrix.device)
    band_data = matrix.index_select(0, selector)
    band_output = (
        output[0].index_select(0, selector),
        output[1].index_select(0, selector),
    )
    risk, score = e748.band_risk(band_data, band_output)
    orth = e748.orthogonality(band_output, band_indices)
    local595 = band_indices.index(595) if 595 in band_indices else None
    return {
        "band_count": len(band_indices),
        "score_max": float(score.amax().item()),
        "risk_local_indices_at_threshold100": indices(risk),
        "risk_global_indices_at_threshold100": [
            band_indices[value] for value in indices(risk)
        ],
        "band_orthogonality": orth,
        "row595": (
            {
                "band_local_index": local595,
                "score": float(score[local595].item()),
                "orthogonality": e748.orthogonality(
                    (
                        band_output[0][local595 : local595 + 1],
                        band_output[1][local595 : local595 + 1],
                    ),
                    [595],
                ),
            }
            if local595 is not None
            else None
        ),
    }


def checked(matrix: torch.Tensor, output) -> dict:
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "passed": bool(checker[0] and finite),
        "orthogonality": e748.orthogonality(output),
    }


def write(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    repair_source = sub._BAND16_REPAIR512_SOURCE
    result = {
        "experiment": "E753 E751 band aggregate-slot post-integration audit",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "static_scope": {
            "separate_rank0_aggregate_slot": "partial[1] = dot" in repair_source,
            "consumers_read_aggregate_slot1": "partial0[1]" in repair_source,
            "repair_flags_start_after_two_slots": (
                "repair_flags = partial + 2" in repair_source
            ),
            "shared_memory_reserves_two_slots": (
                sub._BAND16_REPAIR512_SHARED_BYTES
                == (64 * 513 + 2 + 512) * 4
            ),
            "production_band_guard_unchanged_at_100": (
                "band_risk = band_score > 100.0"
                in inspect.getsource(sub._mixed512_eigh_scheduled)
            ),
        },
        "counterexample_runs": [],
        "seed_screen": [],
        "decision": "RUNNING",
    }
    if not all(result["static_scope"].values()):
        result["decision"] = "NO_GO_STATIC_SCOPE"
        write(result)
        return

    counterexample, counter_declared = matrix_for(COUNTEREXAMPLE)
    result["counterexample_declared_seed"] = counter_declared
    band_indices = indices(
        sub.mixed_profile_masks(counterexample)["band"]
    )
    result["counterexample_band_global_indices"] = band_indices
    for iteration in range(REPEATS):
        disturbance = e748.disturb(iteration)
        output = sub.custom_kernel(counterexample)
        torch.cuda.synchronize()
        check = checked(counterexample, output)
        band = band_diagnostics(counterexample, output, band_indices)
        row = {
            "iteration": iteration,
            "disturbance": disturbance,
            "check": check,
            "band": band,
        }
        result["counterexample_runs"].append(row)
        print(
            f"counter {iteration:02d} {disturbance} "
            f"pass={check['passed']} "
            f"worst={check['orthogonality']['worst_global_index']} "
            f"orth={check['orthogonality']['worst_residual']:.8f} "
            f"band_score={band['score_max']:.3f} "
            f"row595_orth="
            f"{band['row595']['orthogonality']['worst_residual']:.8f}",
            flush=True,
        )
        del output
        watchdog(f"counter_{iteration}")
        write(result)

    for rotation in (None, *STANDARD_ROTATIONS):
        matrix, declared = matrix_for(rotation)
        e748.disturb(100 + len(result["seed_screen"]))
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        check = checked(matrix, output)
        local_band_indices = indices(
            sub.mixed_profile_masks(matrix)["band"]
        )
        band = band_diagnostics(matrix, output, local_band_indices)
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "rotation": rotation,
            "declared_seed": declared,
            "check": check,
            "band": band,
        }
        result["seed_screen"].append(row)
        print(
            f"screen {row['label']} pass={check['passed']} "
            f"orth={check['orthogonality']['worst_residual']:.8f} "
            f"band_score={band['score_max']:.3f} "
            f"risk={band['risk_global_indices_at_threshold100']}",
            flush=True,
        )
        del output, matrix
        watchdog(f"screen_{row['label']}")
        write(result)

    result["summary"] = {
        "counterexample_passes": sum(
            row["check"]["passed"] for row in result["counterexample_runs"]
        ),
        "counterexample_max_band_score": max(
            row["band"]["score_max"]
            for row in result["counterexample_runs"]
        ),
        "counterexample_max_row595_orth_residual": max(
            row["band"]["row595"]["orthogonality"]["worst_residual"]
            for row in result["counterexample_runs"]
        ),
        "actual_plus_standard4_passes": sum(
            row["check"]["passed"] for row in result["seed_screen"]
        ),
        "seed_band_risk_masks": {
            row["label"]: row["band"][
                "risk_global_indices_at_threshold100"
            ]
            for row in result["seed_screen"]
        },
    }
    result["gates"] = {
        "counterexample_12_of_12_strict_finite": (
            result["summary"]["counterexample_passes"] == REPEATS
        ),
        "actual_plus_standard4_5_of_5_strict_finite": (
            result["summary"]["actual_plus_standard4_passes"] == 5
        ),
        "no_threshold100_band_fallbacks": all(
            not row["band"]["risk_global_indices_at_threshold100"]
            for row in (
                *result["counterexample_runs"],
                *result["seed_screen"],
            )
        ),
    }
    result["decision"] = (
        "PASS" if all(result["gates"].values()) else "FAIL"
    )
    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    write(result)
    print(json.dumps({
        "decision": result["decision"],
        "summary": result["summary"],
        "gates": result["gates"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
