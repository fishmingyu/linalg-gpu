"""E838 long-tail audit and cheap precision repair for direct-n192."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e838_nearrank_direct192 as exp


OUTPUT = ROOT / "results/e838_nearrank_direct192_tail_0fa22f38.json"
LOG = ROOT / "results/e838_nearrank_direct192_tail_0fa22f38.log"


def score_summary(scores):
    safe = scores["safe"]
    rows = (~safe).nonzero().flatten().tolist()
    limits = scores["limits"]
    summary = {
        "unsafe_rows": rows,
        "unsafe_count": len(rows),
        "limits": limits,
        "max_eigen_score": float(scores["eigen_score"].max().item()),
        "max_orthogonality_score": float(
            scores["orthogonality_score"].max().item()
        ),
        "max_ordering_score": float(scores["ordering_score"].max().item()),
        "rows": {},
    }
    for row in rows:
        eigen = float(scores["eigen_score"][row].item())
        orth = float(scores["orthogonality_score"][row].item())
        order = float(scores["ordering_score"][row].item())
        summary["rows"][str(row)] = {
            "eigen_score": eigen,
            "eigen_limit_ratio": eigen / limits["eigen"],
            "orthogonality_score": orth,
            "orthogonality_limit_ratio": orth / limits["orthogonality"],
            "ordering_score": order,
            "ordering_limit_ratio": order / limits["ordering"],
        }
    return summary


@torch.no_grad()
def audit_raw(data, candidate, steps):
    route_stats = exp.sub._e094_fused_n1024_route(data)[3]
    output = exp.raw_nearrank(data, candidate, steps)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        scores = exp.certificate_scores(data, output, route_stats[:, 4])
    finally:
        torch.set_float32_matmul_precision(previous)
    del output
    return score_summary(scores)


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = exp.environment("tail_start")
    rotations = {}
    for rotation in (17, 5907, 99173, 20260703):
        declared = _combine(770005, rotation)
        data = generate_input(
            60, 1024, 0, benchmark_input_seed(declared), "nearrank"
        )
        production_output, production_fallbacks = exp.audit_parent(data, False)
        production = {
            "fallbacks": production_fallbacks,
            "checker": list(check_implementation(data, production_output)),
            "certificate": audit_raw(data, False, 23),
        }
        candidates = {}
        for steps in (23, 24, 25):
            output, fallbacks = exp.audit_parent(data, True, steps)
            candidates[str(steps)] = {
                "fallbacks": fallbacks,
                "checker": list(check_implementation(data, output)),
                "certificate": audit_raw(data, True, steps),
            }
            del output
        rotations[str(rotation)] = {
            "production": production,
            "candidates": candidates,
        }
        del data, production_output

    safe_steps = []
    for steps in (23, 24, 25):
        key = str(steps)
        if all(
            row["candidates"][key]["checker"][0]
            and row["candidates"][key]["certificate"]["unsafe_count"]
            <= row["production"]["certificate"]["unsafe_count"]
            for row in rotations.values()
        ):
            safe_steps.append(steps)
    selected_steps = min(safe_steps) if safe_steps else None

    actual = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    timings = {"steps23": exp.paired_parent(actual, 8, 23)}
    if selected_steps is not None and selected_steps != 23:
        timings[f"steps{selected_steps}"] = exp.paired_parent(
            actual, 16, selected_steps
        )
    result = {
        "experiment": "E838 direct-n192 long-tail and Sturm precision audit",
        "measurement_hash": exp.EXPECTED_HASH,
        "environment_start": start,
        "rotations": rotations,
        "safe_steps": safe_steps,
        "selected_steps": selected_steps,
        "actual_parent_timings": timings,
        "decision": (
            "GO_PRECISION_VARIANT"
            if selected_steps is not None
            and timings[f"steps{selected_steps}"]["median_paired_saving_ms"] >= 2.0
            else "NO_GO"
        ),
        "production_modified": False,
        "environment_finish": exp.environment("tail_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"selected_steps={selected_steps} safe_steps={safe_steps}",
        f"timings={timings}",
        f"decision={result['decision']}",
    ]
    for rotation, row in rotations.items():
        lines.append(
            f"rotation={rotation} production_fallbacks={row['production']['fallbacks']} "
            f"production_unsafe={row['production']['certificate']['unsafe_rows']}"
        )
        for steps, candidate in row["candidates"].items():
            lines.append(
                f"  steps={steps} fallbacks={candidate['fallbacks']} "
                f"unsafe={candidate['certificate']['unsafe_rows']} "
                f"checker={candidate['checker'][0]}"
            )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
