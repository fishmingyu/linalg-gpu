"""Wide fuzz confirmation of the A-only positive384 Newton removal."""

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
from research import e702_mixed512_lowrank_internal_newton as e702
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770001
ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 17, 31, 41, 42, 97,
    127, 257, 313, 509, 1021, 2027, 4093, 5907, 7919, 8191,
    16381, 32749, 32771, 65535, 65536, 65537, 99991, 99173,
    104729, 131071, 262147, 314159, 524287, 999983, 1234567,
    1618033, 7654321, 8675309, 11235813, 20260703, 20260704,
    31415927, 42424242, 987654321, 1073741824, 2147483647,
)
OUTPUT = ROOT / "results/e746_lowrank_a_only_fuzz.json"
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    if len(ROTATIONS) != 48 or len(set(ROTATIONS)) != 48:
        raise RuntimeError("expected exactly 48 unique E741 fuzz rotations")
    if 20260704 not in ROTATIONS:
        raise RuntimeError("known E738 counterexample must be included")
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


def build_a_only():
    source = inspect.getsource(ORIGINAL_POSITIVE).replace(
        "def _e212_mixed_positive384_eigh(",
        "def e746_a_only_positive384_eigh(",
        1,
    )
    child = """    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
"""
    root = """    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram
"""
    if source.count(child) != 1 or source.count(root) != 1:
        raise RuntimeError("positive384 Newton anchors changed")
    source = source.replace(child, "", 1).replace(root, "", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e746_a_only_positive384_eigh"], source


A_ONLY, A_ONLY_SOURCE = build_a_only()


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


@contextmanager
def patched(candidate: bool):
    sub._e212_mixed_positive384_eigh = A_ONLY if candidate else ORIGINAL_POSITIVE
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def parent_with_mask(matrix: torch.Tensor, candidate: bool):
    masks = []

    def certificate(data, vectors, values, windows, eigen_margin):
        repair = e702.certificate_repair_mask(
            data, vectors, values, windows, eigen_margin
        )
        masks.append(repair.detach().clone())
        return ORIGINAL_CERTIFICATE(
            data, vectors, values, windows, eigen_margin
        )

    sub._e668_certify_mixed512_output = certificate
    try:
        output = parent(matrix, candidate)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"expected one E668 certificate, got {len(masks)}")
    return output, masks[0]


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
    }


def indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(old, new, pairs: int) -> dict:
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
        watchdog(f"parent16_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    static_scope = {
        "removed_child_newton": "child_gram =" not in A_ONLY_SOURCE,
        "removed_root_newton": "root_gram =" not in A_ONLY_SOURCE,
        "retained_original_child_window": (
            "child_vectors[:, :, 88:104]" in A_ONLY_SOURCE
        ),
        "retained_original_root_window": (
            "vectors[:, :, 176:208]" in A_ONLY_SOURCE
        ),
        "retained_rayleigh": "rayleigh = vectors.mT" in A_ONLY_SOURCE,
        "retained_top16": ".topk(\n        16, dim=-1" in A_ONLY_SOURCE,
        "retained_outer_full512_newton": (
            "vectors = vectors @ gram"
            in inspect.getsource(sub._e212_mixed_lowrank512)
        ),
        "retained_original_certificate": bool(
            sub._e668_certify_mixed512_output is ORIGINAL_CERTIFICATE
        ),
    }
    result = {
        "experiment": "E746 A-only lowrank broad fuzz confirmation",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "rotation_count": len(ROTATIONS),
        "rotations": list(ROTATIONS),
        "static_scope": static_scope,
        "checks": [],
        "parent16": None,
        "decision": "RUNNING",
    }
    if not all(static_scope.values()):
        result["decision"] = "NO_GO_STATIC_SCOPE"
        write_result(result)
        return

    actual = None
    for ordinal, rotation in enumerate((None, *ROTATIONS)):
        matrix, declared = matrix_for(rotation)
        if rotation is None:
            actual = matrix
        production, production_mask = parent_with_mask(matrix, False)
        candidate, candidate_mask = parent_with_mask(matrix, True)
        production_check = checked(matrix, production)
        candidate_check = checked(matrix, candidate)
        mask_equal = bool(torch.equal(production_mask, candidate_mask))
        row = {
            "ordinal": ordinal,
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "rotation": rotation,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "production": production_check,
            "candidate": candidate_check,
            "production_repair_indices": indices(production_mask),
            "candidate_repair_indices": indices(candidate_mask),
            "certificate_mask_equal": mask_equal,
        }
        row["safe"] = bool(
            production_check["passed"]
            and candidate_check["passed"]
            and mask_equal
        )
        result["checks"].append(row)
        print(
            f"{ordinal:02d}/{len(ROTATIONS):02d} {row['label']} "
            f"strict={candidate_check['passed']} finite={candidate_check['finite']} "
            f"mask_equal={mask_equal} repair="
            f"{row['production_repair_indices']}/"
            f"{row['candidate_repair_indices']}",
            flush=True,
        )
        del production, candidate
        watchdog(row["label"])
        if rotation is not None:
            del matrix
        if not row["safe"]:
            result["decision"] = "NO_GO_FIRST_FAILURE"
            result["first_failure"] = row
            result["submission_sha256_at_finish"] = source_hash()
            write_result(result)
            return
        if ordinal % 8 == 0:
            write_result(result)

    repair_cases = [
        row for row in result["checks"] if row["production_repair_indices"]
    ]
    result["summary"] = {
        "cases": len(result["checks"]),
        "all_strict_finite": all(
            row["production"]["passed"] and row["candidate"]["passed"]
            for row in result["checks"]
        ),
        "all_certificate_masks_equal": all(
            row["certificate_mask_equal"] for row in result["checks"]
        ),
        "cases_with_exact_repair": len(repair_cases),
        "repair_cases": [
            {
                "label": row["label"],
                "indices": row["production_repair_indices"],
            }
            for row in repair_cases
        ],
    }
    result["parent16"] = paired(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        16,
    )
    result["gates"] = {
        "actual_plus_48_strict_finite_masks_equal": bool(
            result["summary"]["all_strict_finite"]
            and result["summary"]["all_certificate_masks_equal"]
        ),
        "counterexample_20260704_passed": next(
            row["safe"]
            for row in result["checks"]
            if row["rotation"] == 20260704
        ),
        "median_paired_saving_at_least_0_3_ms": (
            result["parent16"]["median_paired_saving_ms"] >= 0.3
        ),
        "candidate_wins_at_least_10_of_16": (
            result["parent16"]["candidate_wins"] >= 10
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO_PERFORMANCE"
    )
    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    print(json.dumps({
        "decision": result["decision"],
        "cases": result["summary"]["cases"],
        "repair_cases": result["summary"]["repair_cases"],
        "parent_saving_ms": result["parent16"][
            "median_paired_saving_ms"
        ],
        "parent_wins": result["parent16"]["candidate_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
