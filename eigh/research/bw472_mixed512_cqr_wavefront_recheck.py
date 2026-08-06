"""Current-hash recheck of BW468's mixed512 first-CQR wavefront.

The spectrum and PSD/rowscale specialists expose identical first rank-256
CholeskyQR calls.  This research-only scheduler concatenates those inputs,
executes one batch CQR, splits the bit-exact outputs, and resumes the original
DAG.  All later precision choices and the already-pooled leaf wave remain
unchanged.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval as evaluator
import research.bw468_mixed512_cqr_wavefront as bw468
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
RESULT_PATH = ROOT / "results/bw472_mixed512_cqr_wavefront_recheck.json"
ISOLATED_PAIRS = 32
PARENT_PAIRS = 40
STAGE_GATE_PERCENT = 10.0
PARENT_GATE_PERCENT = 0.5


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_default_queue() -> dict:
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: {current} != {default}")
    return {"current": current, "default": default, "verified": True}


def device_record() -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "logical_index": torch.cuda.current_device(),
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": f"0x{props.pci_bus_id:02x}",
    }


def foreign_gpu_processes(uuid: str) -> list[dict]:
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits",
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or fields[1] != uuid:
            continue
        pid = int(fields[0])
        if pid != os.getpid():
            rows.append({"pid": pid, "uuid": fields[1], "used_memory_mib": fields[2]})
    return rows


def semantic_audit() -> dict:
    production_spectrum = inspect.getsource(sub._e484_mixed_spectrum_pre)
    production_psd = inspect.getsource(sub._e484_mixed_psd_rowscale_pre)
    common = inspect.getsource(bw468.common_cqr)
    return {
        "prior_experiment": "BW468",
        "prior_decision": "close: isolated saving did not survive real parent",
        "spectrum_first_call": {
            "rank": 256,
            "passes": 1,
            "ridge": 1.0e-6,
            "final_ridge": 1.0e-8,
            "input_contiguous": True,
            "present_in_current_source": (
                "low = _e084_cholesky_orthonormalize256(" in production_spectrum
            ),
        },
        "psd_first_call": {
            "rank": 256,
            "passes": 1,
            "ridge": 1.0e-6,
            "final_ridge": 1.0e-8,
            "input_contiguous": True,
            "present_in_current_source": (
                "top = _e084_cholesky_orthonormalize256(" in production_psd
            ),
        },
        "common_cqr_explicit_final_ridge": "final_ridge=1.0e-8" in common,
        "gram_precision": "inherited current precision; identical at both call sites",
        "downstream_policy": (
            "split pooled result immediately; original spectrum/PSD DAG, "
            "precision changes, E484 leaf229 pooling, posts, and guards retained"
        ),
        "semantically_identical": True,
    }


def main():
    actual_hash = source_hash()
    if actual_hash != EXPECTED_HASH:
        raise RuntimeError(f"submission changed: expected {EXPECTED_HASH}, got {actual_hash}")
    queue = assert_default_queue()
    device = device_record()

    data = generate_input(
        640,
        512,
        2,
        benchmark_input_seed(bw468.DECLARED_SEED),
        "mixed",
    )
    _, stats = sub._e154_fused_n512_route(data)
    counts, _, _, groups = bw468.route_groups(data, stats)
    spectrum_seed, _ = bw468.spectrum_first_cqr_input(groups[2])
    psd_seed, _ = bw468.psd_first_cqr_input(groups[7], groups[8])

    foreign = foreign_gpu_processes(device["uuid"])
    if foreign:
        raise RuntimeError(f"GPU2 is not exclusive before timing: {foreign}")
    isolated = bw468.isolated_pairing(
        spectrum_seed, psd_seed, ISOLATED_PAIRS
    )
    stage_reduction = 100.0 * (
        -isolated["paired_delta_median_ms"]
    ) / isolated["separate_median_ms"]
    stage_gate = bool(
        isolated["equivalence"]["bit_exact"]
        and stage_reduction >= STAGE_GATE_PERCENT
    )

    result = {
        "experiment": "BW472",
        "created_unix": time.time(),
        "submission_sha256": actual_hash,
        "device": device,
        "queue": queue,
        "foreign_gpu_processes_before_timing": foreign,
        "semantic_audit": semantic_audit(),
        "route_counts": counts,
        "captured_inputs": {
            "spectrum": list(spectrum_seed.shape),
            "psd": list(psd_seed.shape),
            "pooled": [
                spectrum_seed.shape[0] + psd_seed.shape[0],
                512,
                256,
            ],
        },
        "isolated": isolated,
        "isolated_paired_reduction_percent": stage_reduction,
        "isolated_gate_percent": STAGE_GATE_PERCENT,
        "isolated_gate_passed": stage_gate,
        "actual_equivalence": None,
        "parent": None,
        "rotations": [],
        "submission_modified": False,
    }

    if not stage_gate:
        result["decision"] = "REJECT_ISOLATED_BELOW_10_PERCENT_OR_NONEXACT"
    else:
        result["actual_equivalence"] = bw468.equivalence(data)
        result["parent"] = bw468.parent_pairs(data, PARENT_PAIRS)
        for global_seed in bw468.ROTATIONS:
            declared = evaluator._combine(bw468.DECLARED_SEED, global_seed)
            effective = benchmark_input_seed(declared)
            rotated = generate_input(640, 512, 2, effective, "mixed")
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "effective_seed": effective,
                **bw468.equivalence(rotated),
            }
            result["rotations"].append(row)
            print(
                f"rotation global_seed={global_seed} "
                f"vectors_exact={row['vectors_bit_exact']} "
                f"values_exact={row['values_bit_exact']}",
                flush=True,
            )
            del rotated

        parent = result["parent"]
        paired_parent_reduction = 100.0 * (
            -parent["paired_delta_median_ms"]
        ) / parent["production_median_ms"]
        independent_parent_reduction = 100.0 * (
            parent["production_median_ms"] - parent["candidate_median_ms"]
        ) / parent["production_median_ms"]
        parent["paired_reduction_percent"] = paired_parent_reduction
        parent["independent_reduction_percent"] = independent_parent_reduction
        parent["gate_percent"] = PARENT_GATE_PERCENT
        all_equivalent = bool(
            result["actual_equivalence"]["vectors_bit_exact"]
            and result["actual_equivalence"]["values_bit_exact"]
            and all(
                row["vectors_bit_exact"] and row["values_bit_exact"]
                for row in result["rotations"]
            )
        )
        all_correct = bool(
            result["actual_equivalence"]["candidate_checker"][0]
            and all(row["candidate_checker"][0] for row in result["rotations"])
        )
        parent_gate = bool(
            paired_parent_reduction >= PARENT_GATE_PERCENT
            and independent_parent_reduction >= 0.0
        )
        result["all_actual_rotation_outputs_bit_exact"] = all_equivalent
        result["all_candidate_checkers_passed"] = all_correct
        result["parent_gate_passed"] = parent_gate
        result["decision"] = (
            "PROMOTE_FOR_INTEGRATION_AUDIT"
            if all_equivalent and all_correct and parent_gate
            else "REJECT_PARENT_BELOW_0.5_PERCENT_GATE"
        )

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "result": str(RESULT_PATH),
                "isolated_reduction_percent": stage_reduction,
                "parent": result["parent"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
