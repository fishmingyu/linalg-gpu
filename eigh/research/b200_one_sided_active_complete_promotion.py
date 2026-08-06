"""Formal stage24, actual+four-rotation, then parent32 promotion gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import b200_one_sided_active_complete as exp


EXPECTED_SHAPES = {
    "rankdef512": {(384, 192), (192, 96)},
    "lapack512": {(256, 128)},
}


@torch.no_grad()
def checked_candidate(data, route, capture=None):
    original_eigh = torch.linalg.eigh
    fallback = {"full_n512_calls": 0, "full_n512_rows": 0}

    def counted_eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            fallback["full_n512_calls"] += 1
            fallback["full_n512_rows"] += int(matrix.shape[0])
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted_eigh
    try:
        with exp.patched(route, capture):
            output = sub.custom_kernel(data)
        checker = check_implementation(data, output)
    finally:
        torch.linalg.eigh = original_eigh
    return output, checker, fallback


@torch.no_grad()
def stage24(raw, pairs):
    timing = exp.paired(
        {
            "production": lambda: exp.baseline_dependency(raw),
            "candidate": lambda: exp.active_complete(raw),
        },
        pairs,
    )
    basis = exp.active_complete(raw)
    identity = torch.eye(raw.shape[1], device=raw.device)
    timing["candidate_orthogonality_max"] = float(
        (basis.mT @ basis - identity).abs().amax().item()
    )
    return timing


@torch.no_grad()
def run(args):
    result = {
        "experiment": "B200 one-sided active complete-QR promotion",
        "submission_sha256": exp.EXPECTED_HASH,
        "environment": exp.assert_environment(),
        "default_stream_only": True,
        "sequence": "stage24 -> actual+four rotations -> parent32",
        "routes": {},
    }
    for route in ("rankdef512", "lapack512"):
        data = exp.matrix_for(route)
        capture = {}
        candidate, actual_checker, fallback = checked_candidate(
            data, route, capture
        )
        production = sub.custom_kernel(data)
        production_checker = check_implementation(data, production)
        observed_shapes = set(capture)
        coverage_ok = observed_shapes == EXPECTED_SHAPES[route]
        stages = {
            f"{rows}x{active}": stage24(raw, args.stage_pairs)
            for (rows, active), raw in capture.items()
        }
        stage_faster = all(
            row["median_paired_saving_ms"] > 0.0
            and row["wins"] >= 18
            for row in stages.values()
        )
        stage_ok = bool(
            actual_checker[0]
            and production_checker[0]
            and coverage_ok
            and stage_faster
            and fallback["full_n512_rows"] == 0
        )
        rotations = []
        if stage_ok:
            for global_seed in exp.ROTATIONS:
                rotated = exp.matrix_for(route, seed=global_seed)
                output, checker, rotated_fallback = checked_candidate(
                    rotated, route
                )
                rotations.append(
                    {
                        "global_seed": global_seed,
                        "checker": checker,
                        "fallback": rotated_fallback,
                    }
                )
                print(
                    f"{route} rotation={global_seed} check={checker[0]} "
                    f"fallback_rows={rotated_fallback['full_n512_rows']}",
                    flush=True,
                )
                del rotated, output
        rotations_ok = bool(
            len(rotations) == len(exp.ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            and all(row["fallback"]["full_n512_rows"] == 0 for row in rotations)
        )
        parent32 = None
        if rotations_ok:
            parent32 = exp.paired(
                {
                    "production": lambda: exp.parent(data, route, False),
                    "candidate": lambda: exp.parent(data, route, True),
                },
                args.parent_pairs,
            )
        result["routes"][route] = {
            "input_shape": list(data.shape),
            "actual": {
                "production_checker": production_checker,
                "candidate_checker": actual_checker,
                "candidate_full_n512_fallback": fallback,
                "coverage_shapes": [list(shape) for shape in sorted(observed_shapes)],
                "coverage_ok": coverage_ok,
            },
            "stage24": stages,
            "stage_gate_ok": stage_ok,
            "rotations": rotations,
            "rotations_ok": rotations_ok,
            "parent32": parent32,
            "promotion_gate": bool(
                rotations_ok
                and parent32 is not None
                and parent32["median_paired_saving_ms"] >= 0.5
                and parent32["wins"] >= 24
            ),
        }
        if parent32 is not None:
            print(
                f"{route} parent32 saving="
                f"{parent32['median_paired_saving_ms']:.6f}ms "
                f"wins={parent32['wins']}/{parent32['pairs']}",
                flush=True,
            )
        del data, candidate, production, capture

    result["promoted_routes"] = [
        route
        for route, row in result["routes"].items()
        if row["promotion_gate"]
    ]
    result["decision"] = (
        "PROMOTE" if result["promoted_routes"] else "NO_GO_FORMAL_GATE"
    )
    result["submission_sha256_at_finish"] = exp.source_hash()
    if result["submission_sha256_at_finish"] != exp.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during promotion run")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_one_sided_active_complete_promotion.json",
    )
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "promoted_routes": result["promoted_routes"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
