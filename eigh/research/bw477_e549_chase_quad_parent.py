"""Parent continuation for BW476's bitwise-exact chase quad candidate."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.bw476_e549_chase_quad as exp
from eval import _combine
from research.benchmark_inputs import benchmark_input_seed


RESULT_PATH = exp.ROOT / "results/bw477_e549_chase_quad_parent.json"


@torch.no_grad()
def main():
    exp.assert_hash("parent_continuation_start")
    stage_result = json.loads(exp.RESULT_PATH.read_text())
    if not (
        stage_result["stage_difference"]["tridiagonal_bitwise_equal"]
        and stage_result["stage_difference"]["reflector_bitwise_equal"]
        and stage_result["stage_timing"]["paired_saving_median_ms"] >= 2.5
    ):
        raise RuntimeError("BW476 absolute-saving override prerequisites not met")

    actual = exp.matrix_for(exp.DECLARED_SEED)
    actual_checks = exp.parent_checks(actual)
    parent_timing = None
    if all(check[0] for check in actual_checks.values()):
        parent_timing = exp.strict_pairs(
            lambda: exp.parent(actual, False),
            lambda: exp.parent(actual, True),
            32,
            "parent",
        )

    rotations = []
    for global_seed in exp.ROTATIONS:
        declared = _combine(exp.DECLARED_SEED, global_seed)
        data = exp.matrix_for(declared)
        checks = exp.parent_checks(data)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "checks": checks,
        }
        rotations.append(row)
        print(f"rotation={global_seed} checks={checks}", flush=True)
        del data
        exp.assert_hash(f"parent_continuation_rotation_{global_seed}")

    all_checks = bool(
        all(check[0] for check in actual_checks.values())
        and len(rotations) == 4
        and all(
            all(check[0] for check in row["checks"].values())
            for row in rotations
        )
    )
    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_reduction_fraction"] >= 0.005
    )
    promote = parent_gate and all_checks
    result = {
        "experiment": "BW477_e549_chase_quad_parent",
        "submission_sha256_before": exp.EXPECTED_HASH,
        "submission_sha256_after": exp.source_hash(),
        "submission_modified": False,
        "device": stage_result["device"],
        "stage_evidence": {
            "source": str(exp.RESULT_PATH.relative_to(exp.ROOT)),
            "tridiagonal_bitwise_equal": True,
            "reflector_bitwise_equal": True,
            "pairs": stage_result["stage_timing"]["pairs"],
            "candidate_faster_pairs": stage_result["stage_timing"]["candidate_faster_pairs"],
            "production_median_ms": stage_result["stage_timing"]["production_median_ms"],
            "candidate_median_ms": stage_result["stage_timing"]["candidate_median_ms"],
            "paired_saving_median_ms": stage_result["stage_timing"]["paired_saving_median_ms"],
            "paired_reduction_fraction": stage_result["stage_timing"]["paired_reduction_fraction"],
            "override": "continue because absolute saving >=2.5ms and outputs are bitwise exact",
        },
        "actual_checks": actual_checks,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "gate": {
            "parent_ge_half_percent_32_pairs": parent_gate,
            "actual_and_four_rotations_all_check": all_checks,
            "passed": promote,
        },
        "decision": (
            "PROMOTE_ROUTE_LOCAL_CHASE_QUAD"
            if promote
            else "REJECT_PARENT_OR_CORRECTNESS_GATE"
        ),
        "minimal_current_hash_patch_plan": None,
    }
    if promote:
        source_line = inspect.getsourcelines(
            exp.sub._e549_band32_n1024_cluster4_kernel
        )[1]
        result["minimal_current_hash_patch_plan"] = {
            "required_submission_sha256": exp.EXPECTED_HASH,
            "scope": "only E549 n1024 band-chase kernel source/factory",
            "factory_line": source_line,
            "changes": [
                "rename the CUDA symbol/cache key from e549_band32_n1024_cluster4 to e549_band32_n1024_cluster4_quad",
                "expand left_projection, right_projection, and scalar shared state to four subgroup-indexed copies",
                "inside the independent block loop, split 32 warps into four 8-warp subgroups when block_wave+13<block_count",
                "process blocks block_wave + subgroup*4 concurrently and advance the wave by 16",
                "retain the original all-32-warp block+=4 loop for the unpaired tail",
            ],
            "unchanged": [
                "native-band mask and dense/native common-wave ordering",
                "dense-to-B32 reduction and panels",
                "tridiagonal solve steps42",
                "two high polar iterations",
                "operator replay/H64 implementation",
                "dense panel backtransform and output scatter",
                "default CUDA queue; no streams or events",
            ],
            "correctness_basis": "candidate tridiagonal and reflector tensors are bitwise equal to production",
        }
    exp.assert_hash("parent_continuation_finish")
    result["submission_sha256_after"] = exp.source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "actual_checks": actual_checks,
                "parent_timing": parent_timing,
                "rotations": rotations,
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
