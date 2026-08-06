"""Broad deterministic fuzz review of the E738 mixed-lowrank combination."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e738_mixed512_lowrank_combined as e738


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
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
OUTPUT = ROOT / "results/e741_mixed512_lowrank_fuzz.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def assert_environment() -> dict:
    watchdog("environment")
    if len(ROTATIONS) < 40 or len(set(ROTATIONS)) != len(ROTATIONS):
        raise RuntimeError("fuzz rotations must contain >=40 unique seeds")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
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


def patch_description() -> dict:
    return {
        "only_function_changed": "_e212_mixed_positive384_eigh",
        "current_function_anchor": "submission.py:9541",
        "edits": [
            {
                "anchor": "child_window around submission.py:9557",
                "change": "expand 88:104 to 80:112 in both selection and writeback",
            },
            {
                "anchor": "child_gram block around submission.py:9562",
                "change": "delete the four-line child full-384 Newton block",
            },
            {
                "anchor": "root_window around submission.py:9577",
                "change": "expand 176:208 to 160:208 in both selection and writeback",
            },
            {
                "anchor": "root_gram block around submission.py:9582",
                "change": "delete the four-line root full-384 Newton block",
            },
            {
                "anchor": "rayleigh/top16 tail around submission.py:9586-9606",
                "change": (
                    "replace full Q^T A Q, off-diagonal top16 RR, scatter, and sort "
                    "with base=torch.logspace(-2,0,384), "
                    "scale=trace(data)/sum(base), values=scale[:,None]*base[None,:]"
                ),
            },
        ],
        "must_remain_unchanged": [
            "_e212_mixed_lowrank512 positive call at submission.py:9643",
            "outer full512 Newton at submission.py:9647-9650",
            "outer E668-backed certificate at submission.py:9660-9672",
            "all routing and exact-repair behavior",
        ],
        "research_implementation": "research/e738_mixed512_lowrank_combined.py::COMBINED",
    }


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    observed_at_start = source_hash()
    if observed_at_start != EXPECTED_HASH:
        result = {
            "experiment": "E741 broad E738 mixed-lowrank fuzz review",
            "submission_sha256": EXPECTED_HASH,
            "submission_sha256_at_start": observed_at_start,
            "submission_modified": False,
            "rotation_count": len(ROTATIONS),
            "rotations": list(ROTATIONS),
            "minimum_patch": patch_description(),
            "checks": [],
            "decision": "NO_GO_SOURCE_DRIFT",
            "reason": (
                "locked submission.py changed before the first GPU case; "
                "the >=40-rotation campaign was intentionally not started"
            ),
        }
        write_result(result)
        print(json.dumps({
            "decision": result["decision"],
            "expected": EXPECTED_HASH,
            "observed": observed_at_start,
        }, indent=2), flush=True)
        return
    result = {
        "experiment": "E741 broad E738 mixed-lowrank fuzz review",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "rotation_count": len(ROTATIONS),
        "rotations": list(ROTATIONS),
        "minimum_patch": patch_description(),
        "checks": [],
        "decision": "RUNNING",
    }
    static_ok = bool(
        e738.FUNCTIONS["combined"] is e738.COMBINED
        and sub._e212_mixed_positive384_eigh is e738.ORIGINAL_POSITIVE
        and sub._e668_certify_mixed512_output is e738.ORIGINAL_CERTIFICATE
        and "vectors = vectors @ gram"
        in __import__("inspect").getsource(sub._e212_mixed_lowrank512)
    )
    result["static_scope_ok"] = static_ok
    if not static_ok:
        result["decision"] = "NO_GO_STATIC_SCOPE"
        write_result(result)
        raise SystemExit(1)

    all_safe = True
    for index, rotation in enumerate((None, *ROTATIONS)):
        matrix, declared = matrix_for(rotation)
        production, production_mask = e738.parent_with_mask(
            matrix, "production"
        )
        candidate, candidate_mask = e738.parent_with_mask(
            matrix, "combined"
        )
        production_check = checked(matrix, production)
        candidate_check = checked(matrix, candidate)
        production_indices = indices(production_mask)
        candidate_indices = indices(candidate_mask)
        mask_equal = bool(torch.equal(production_mask, candidate_mask))
        safe = bool(
            production_check["passed"]
            and candidate_check["passed"]
            and mask_equal
        )
        row = {
            "ordinal": index,
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "rotation": rotation,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "production": production_check,
            "candidate": candidate_check,
            "production_repair_indices": production_indices,
            "candidate_repair_indices": candidate_indices,
            "certificate_mask_equal": mask_equal,
            "safe": safe,
        }
        result["checks"].append(row)
        all_safe = all_safe and safe
        print(
            f"{index:02d}/{len(ROTATIONS):02d} {row['label']} "
            f"strict={candidate_check['passed']} finite={candidate_check['finite']} "
            f"mask_equal={mask_equal} repair={production_indices}/{candidate_indices}",
            flush=True,
        )
        del production, candidate, matrix
        watchdog(row["label"])
        if not safe:
            result["decision"] = "NO_GO_FIRST_DRIFT"
            result["first_failure"] = row
            result["submission_sha256_at_finish"] = source_hash()
            write_result(result)
            print(json.dumps({
                "decision": result["decision"],
                "first_failure": row["label"],
            }, indent=2), flush=True)
            return
        # Keep a recoverable audit trail during the long seed campaign.
        if index % 8 == 0:
            write_result(result)

    repair_cases = [
        row for row in result["checks"] if row["production_repair_indices"]
    ]
    result["summary"] = {
        "cases": len(result["checks"]),
        "fuzz_rotations": len(ROTATIONS),
        "all_parent_strict_finite": all_safe,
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
    result["decision"] = "GO_WIDE_FUZZ"
    result["submission_sha256_at_finish"] = source_hash()
    watchdog("finish")
    write_result(result)
    print(json.dumps({
        "decision": result["decision"],
        "cases": result["summary"]["cases"],
        "repair_cases": result["summary"]["cases_with_exact_repair"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
