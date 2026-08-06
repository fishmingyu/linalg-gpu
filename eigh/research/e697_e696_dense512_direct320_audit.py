"""Promotion audit for E696 dense512 reuse of mixed direct-n320 backend."""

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
from utils import clear_l2_cache


EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
ROTATIONS = (None, 17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e697_e696_dense512_direct320_audit.json"
LOG = ROOT / "results/e697_e696_dense512_direct320_audit.log"
ORIGINAL = sub._e083_dense512
ORIGINAL_FINITE = sub._e083_finite_rows


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"hash drift at {stage}: {observed}")


def environment():
    watchdog("environment")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    if uuid != GPU3_UUID:
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3
                and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 processes: {foreign}")
    return {
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


@torch.no_grad()
def candidate(data):
    vectors, values = sub.mixed_dense_fast(data)
    failed = ~sub._e083_finite_rows(vectors, values)
    if not bool(failed.any().item()):
        return vectors, values
    safe_vectors, safe_values = ORIGINAL(data[failed].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = safe_vectors
    values[failed] = safe_values
    return vectors, values


@contextlib.contextmanager
def patched(use_candidate):
    sub._e083_dense512 = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL


def matrix_for(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    ), declared


@torch.no_grad()
def call_counted(data, use_candidate):
    finite_masks = []
    full_eigh = {"calls": 0, "rows": 0}
    original_eigh = torch.linalg.eigh

    def finite(vectors, values):
        safe = ORIGINAL_FINITE(vectors, values)
        finite_masks.append((~safe).detach().clone())
        return safe

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            full_eigh["calls"] += 1
            full_eigh["rows"] += int(matrix.shape[0])
        return original_eigh(matrix, *args, **kwargs)

    sub._e083_finite_rows = finite
    torch.linalg.eigh = eigh
    try:
        with patched(use_candidate):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e083_finite_rows = ORIGINAL_FINITE
        torch.linalg.eigh = original_eigh
    checker = check_implementation(data, output)
    finite_output = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    masks = [
        {
            "rows": int(mask.sum().item()),
            "indices": [int(x) for x in torch.nonzero(mask)[:, 0].cpu().tolist()],
        }
        for mask in finite_masks
    ]
    del output
    return {
        "checker": checker,
        "all_finite": finite_output,
        "passed": bool(checker[0] and finite_output),
        "finite_check_sequence": masks,
        "full_n512_eigh": full_eigh,
    }


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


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


def paired(data, pairs, lines):
    old = lambda: parent(data, False)
    new = lambda: parent(data, True)
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (
            (("production", old), ("candidate", new))
            if index % 2 == 0
            else (("candidate", new), ("production", old))
        )
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"parent pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"parent_{index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    watchdog("start")
    before = environment()
    lines = [f"start_hash={source_hash()}"]
    checks = []
    actual = None
    for rotation in ROTATIONS:
        matrix, declared = matrix_for(rotation)
        if rotation is None:
            actual = matrix
        production = call_counted(matrix, False)
        candidate_result = call_counted(matrix, True)
        production_first = (
            production["finite_check_sequence"][0]
            if production["finite_check_sequence"] else None
        )
        candidate_first = (
            candidate_result["finite_check_sequence"][0]
            if candidate_result["finite_check_sequence"] else None
        )
        fallback_equal = bool(
            production_first == candidate_first
            and production["full_n512_eigh"] == candidate_result["full_n512_eigh"]
        )
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "production": production,
            "candidate": candidate_result,
            "first_fallback_mask_equal": production_first == candidate_first,
            "full_n512_eigh_equal": (
                production["full_n512_eigh"]
                == candidate_result["full_n512_eigh"]
            ),
            "fallback_equivalent": fallback_equal,
        }
        row["passed"] = bool(
            production["passed"] and candidate_result["passed"]
            and fallback_equal
        )
        checks.append(row)
        line = (
            f"rotation={rotation} prod_strict={production['passed']} "
            f"cand_strict={candidate_result['passed']} "
            f"prod_masks={production['finite_check_sequence']} "
            f"cand_masks={candidate_result['finite_check_sequence']} "
            f"prod_full={production['full_n512_eigh']} "
            f"cand_full={candidate_result['full_n512_eigh']} "
            f"fallback_equal={fallback_equal}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"rotation_{rotation}")
        if rotation is not None:
            del matrix

    strict = all(row["passed"] for row in checks)
    timing = paired(actual, 32, lines) if strict else None
    gate = bool(
        timing is not None
        and timing["paired_saving_median_ms"] >= 0.50
        and timing["candidate_faster_pairs"] >= 24
    )
    decision = "PROMOTE" if strict and gate else (
        "REJECT_CORRECTNESS_OR_FALLBACK" if not strict else "NO_GO_TIMING"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E697 audit of E696 dense512 direct320 backend reuse",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "candidate_behavior": (
            "mixed_dense_fast(data), finite-row guard, original _e083_dense512 "
            "recovery hierarchy only on failed rows"
        ),
        "checks": checks,
        "actual_and_four_rotations_strict_finite_fallback_equivalent": strict,
        "parent32": timing,
        "gate": {"required_saving_ms": 0.50, "required_wins": 24,
                 "required_pairs": 32, "passed": gate},
        "exact_production_patch": {
            "step_1": "rename current _e083_dense512 wrapper to _e083_dense512_conservative",
            "step_2": (
                "new _e083_dense512 calls mixed_dense_fast; computes failed = "
                "~_e083_finite_rows; returns directly when all finite"
            ),
            "step_3": (
                "for failed rows only call _e083_dense512_conservative, clone "
                "outputs, scatter repaired rows"
            ),
            "fallback_added": False,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} strict={strict} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision, "strict": strict, "parent32": timing
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
