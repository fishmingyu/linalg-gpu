"""E743 pre-integration wide audit for pure dense1024 steps20 candidate."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e743_dense1024_leaf_repair_steps20 as experiment


RESULT_PATH = ROOT / "results/e743_dense1024_steps20_wide_audit.json"
# Includes exact and +/-1 neighborhoods of all three rotations where the
# unsafe steps22+skip-repair combination changed certificate masks.
ROTATIONS = (
    16,
    17,
    18,
    5906,
    5907,
    5908,
    99172,
    99173,
    99174,
    101,
    1009,
    4093,
    8191,
    16381,
    32749,
    65521,
    131071,
    262139,
    524287,
    1048573,
    2000003,
    314159,
    271828,
    161803,
)


def isolation_ok(rows: dict) -> bool:
    return all(
        row["checker"][0]
        and row["finite"]
        and row["candidate_activations"] == 0
        and row["candidate_leaf_calls"] == 0
        for row in rows.values()
    )


def write_result(result: dict) -> None:
    result["submission_sha256_after"] = experiment.base.source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def main() -> None:
    experiment.base.assert_hash("wide_start")
    if len(ROTATIONS) < 24 or len(set(ROTATIONS)) != len(ROTATIONS):
        raise RuntimeError("wide audit requires at least 24 unique rotations")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = experiment.base.foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    original_patched = experiment.base.patched
    experiment.base.patched = experiment.patched
    try:
        result = {
            "experiment": "E743 steps20 pre-integration wide audit",
            "submission_sha256_before": experiment.EXPECTED_HASH,
            "submission_modified": False,
            "candidate_mode": "steps20",
            "rotation_count": len(ROTATIONS),
            "rotations": list(ROTATIONS),
            "prior_drift_neighborhoods": {
                "rotation_17": [16, 17, 18],
                "rotation_5907": [5906, 5907, 5908],
                "rotation_99173": [99172, 99173, 99174],
            },
            "environment": {
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "name": props.name,
                "uuid": str(props.uuid),
                "current_stream": current_stream,
                "default_stream": default_stream,
                "foreign_processes": foreign,
            },
            "wide_rows": {},
            "first_drift": None,
            "patch_anchors": {
                "leaf_kernel": (
                    "derive a pure-route s20 solver from _e208_solve256_source; "
                    "keep the shared _e208_solve256_kernel s26 unchanged"
                ),
                "leaf_call": (
                    "only _e507_dense1024_leaf_eigh_skip_newton selects s20; "
                    "retain repair_twisted256_adjacent and WY backtransform"
                ),
                "child_finish_plumbing": (
                    "add child_asymmetric_skip_final_low_cqr to "
                    "dense512_manual_eigh and forward it to the second "
                    "spectral_split_fast_cholesky call"
                ),
                "pure_route_gate": (
                    "_dense_1024_specialized enables child final-low "
                    "normalize only when leaf_eigh_fn is the explicit E507 "
                    "pure-dense1024 leaf; mixed/default/dense2048 stay false"
                ),
                "retained": (
                    "full1024 Newton, Rayleigh recomputation, certificate"
                ),
            },
        }
        experiment.solve_kernel(20)

        for index, rotation in enumerate(ROTATIONS):
            data = experiment.base.matrix_for(rotation)
            production = experiment.base.audited_parent(data, "production")
            candidate = experiment.base.audited_parent(data, "steps20")
            parity = experiment.base.masks_equal(production, candidate)
            safe = bool(candidate["strict"] and candidate["finite"] and parity)
            result["wide_rows"][f"rotation_{rotation}"] = {
                "production": production,
                "candidate": candidate,
                "certificate_masks_equal": parity,
                "safe": safe,
            }
            print(
                f"wide {index + 1:02d}/{len(ROTATIONS)} rotation={rotation} "
                f"strict={candidate['strict']} finite={candidate['finite']} "
                f"masks_equal={parity} "
                f"prod_repair={production['certificate_repair_indices']} "
                f"cand_repair={candidate['certificate_repair_indices']}",
                flush=True,
            )
            del data
            if not safe:
                result["first_drift"] = {
                    "index": index,
                    "rotation": rotation,
                    "strict": candidate["strict"],
                    "finite": candidate["finite"],
                    "certificate_masks_equal": parity,
                }
                result["decision"] = "NO_GO_FIRST_WIDE_DRIFT"
                write_result(result)
                experiment.base.assert_hash("wide_first_drift")
                print(json.dumps(result["first_drift"], indent=2), flush=True)
                return

        result["wide_all_safe"] = True
        result["isolation"] = experiment.base.isolation_checks("steps20")
        result["isolation_ok"] = isolation_ok(result["isolation"])
        if not result["isolation_ok"]:
            result["decision"] = "NO_GO_ISOLATION"
            write_result(result)
            experiment.base.assert_hash("wide_isolation_failure")
            return

        actual = experiment.base.matrix_for()
        result["post_candidate_parent16"] = experiment.base.paired_functions(
            lambda: experiment.base.parent(actual, "production"),
            lambda: experiment.base.parent(actual, "steps20"),
            16,
            "post_candidate_parent",
        )
        result["decision"] = "WIDE_PASS_READY_FOR_MINIMAL_PATCH"
        write_result(result)
        experiment.base.assert_hash("wide_finish")
        timing = result["post_candidate_parent16"]
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "rotation_count": len(ROTATIONS),
                    "isolation_ok": result["isolation_ok"],
                    "post_parent16_saving_ms": timing[
                        "median_paired_saving_ms"
                    ],
                    "post_parent16_wins": timing["candidate_wins"],
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        experiment.base.patched = original_patched


if __name__ == "__main__":
    main()
