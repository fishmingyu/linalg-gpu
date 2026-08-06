"""E771: minimum FP64 root schedule for E765 block-secular deflation.

The experiment keeps E765's pole-aware deflation and four FP32 polar steps
unchanged.  Only the FP64 bisection count and optional single safeguarded
Newton step are varied.  It is research-only and uses the default stream.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e765_block_secular_deflation as e765
from research.e757_block_secular_cluster_repair import setup


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
EXPECTED_GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
STEPS = (22, 26, 30, 34, 38)
NEWTON_STEPS = (0, 1)
DIFFICULT_ROWS = (2, 5, 12, 19, 20, 27)
OUTPUT = ROOT / "results/e771_block_secular_root_schedule.json"
LOG = ROOT / "results/e771_block_secular_root_schedule.log"
LOG_LINES: list[str] = []


def emit(message: str) -> None:
    print(message, flush=True)
    LOG_LINES.append(message)


def write_log() -> None:
    LOG.write_text("\n".join(LOG_LINES) + "\n")


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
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
        raise RuntimeError(f"foreign GPU3 processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def finite(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def solve_scheduled(
    matrix,
    q0,
    q1,
    l0,
    l1,
    coupling,
    *,
    steps: int,
    newton_steps: int,
):
    old_steps = e765.STEPS
    old_newton = e765.NEWTON_STEPS
    e765.STEPS = steps
    e765.NEWTON_STEPS = newton_steps
    try:
        q, l, interval, deflated, orthogonality = e765.solve_one(
            matrix, q0, q1, l0, l1, coupling
        )
        first_attempt = {
            "interval": interval,
            "deflated": deflated,
            "initial_orthogonality": orthogonality,
        }
        adaptive = bool(deflated < 200 and orthogonality > 0.5)
        if adaptive:
            q, l, interval, deflated, orthogonality = e765.solve_one(
                matrix,
                q0,
                q1,
                l0,
                l1,
                coupling,
                pole_scale=1.0e-5,
                weight_scale=3.0e-6,
            )
    finally:
        e765.STEPS = old_steps
        e765.NEWTON_STEPS = old_newton
    return q, l, {
        "interval": interval,
        "deflated": deflated,
        "initial_orthogonality": orthogonality,
        "adaptive_deflation": adaptive,
        "first_attempt": first_attempt,
    }


@torch.no_grad()
def evaluate_row(
    index: int,
    truncated,
    dense_count: int,
    q0,
    q1,
    l0,
    l1,
    coupling,
    *,
    steps: int,
    newton_steps: int,
    keep_output: bool = False,
):
    begin = time.perf_counter()
    q, l, diagnostics = solve_scheduled(
        truncated[index],
        q0[index],
        q1[index],
        l0[index],
        l1[index],
        coupling,
        steps=steps,
        newton_steps=newton_steps,
    )
    torch.cuda.synchronize()
    checked = check_implementation(
        truncated[index : index + 1], (q[None], l[None])
    )
    row = {
        "matrix": index,
        "native": bool(index >= dense_count),
        "checker": list(checked),
        "finite": finite((q, l)),
        **diagnostics,
        "wall_milliseconds": (time.perf_counter() - begin) * 1.0e3,
    }
    if keep_output:
        return row, q, l
    del q, l
    return row


def schedule_name(steps: int, newton_steps: int) -> str:
    return f"steps{steps}_newton{newton_steps}"


def kernelizable_workload(
    *, steps: int, newton_steps: int, matrices: int
) -> dict:
    roots_per_matrix = 1024
    bisection_instances = matrices * roots_per_matrix * steps
    newton_instances = matrices * roots_per_matrix * newton_steps
    vector_instances = matrices * roots_per_matrix
    return {
        "matrices": matrices,
        "roots_per_matrix": roots_per_matrix,
        "fp64_bisection_rounds": steps,
        "fp64_batched_64x64_eigvalsh_instances_for_inertia": (
            bisection_instances
        ),
        "fp64_batched_64x64_eigh_instances_for_newton": newton_instances,
        "fp64_batched_64x64_eigh_instances_for_final_secular_vectors": (
            vector_instances
        ),
        "fp64_64x64_secular_builds_total": (
            bisection_instances + newton_instances + vector_instances
        ),
        "fp64_half_basis_reconstruction_gemms_512x512x1024": 2 * matrices,
        "fp32_polar_steps": 4,
        "fp32_polar_n1024_gemms": 2 * 4 * matrices,
        "fp32_rayleigh_n1024_gemms": matrices,
        "fp32_dense_n1024_gemms_after_roots_total": 9 * matrices,
        "excludes": [
            "two production n512 half solves",
            "dense-to-band reduction",
            "dense panel backtransform",
            "routing and output scatter",
        ],
    }


@torch.no_grad()
def screen_schedule(
    truncated,
    dense_count,
    q0,
    q1,
    l0,
    l1,
    coupling,
    *,
    steps,
    newton_steps,
):
    rows = []
    for index in DIFFICULT_ROWS:
        row = evaluate_row(
            index,
            truncated,
            dense_count,
            q0,
            q1,
            l0,
            l1,
            coupling,
            steps=steps,
            newton_steps=newton_steps,
        )
        rows.append(row)
        emit(
            f"screen steps={steps:02d} newton={newton_steps} "
            f"matrix={index:02d} native={row['native']} "
            f"pass={row['checker'][0]} interval={row['interval']:.3e} "
            f"deflated={row['deflated']} "
            f"orth0={row['initial_orthogonality']:.3g} "
            f"adaptive={row['adaptive_deflation']}"
        )
    return {
        "steps": steps,
        "newton_steps": newton_steps,
        "rows": rows,
        "passed": sum(bool(row["checker"][0]) for row in rows),
        "total": len(rows),
        "all_pass": all(
            row["checker"][0] and row["finite"] for row in rows
        ),
    }


@torch.no_grad()
def exact31_schedule(
    exact,
    native,
    dense,
    panels,
    truncated,
    q0,
    q1,
    l0,
    l1,
    coupling,
    *,
    steps,
    newton_steps,
):
    dense_count = dense.shape[0]
    rows = []
    vectors = []
    values = []
    begin = time.perf_counter()
    for index in range(truncated.shape[0]):
        row, q, l = evaluate_row(
            index,
            truncated,
            dense_count,
            q0,
            q1,
            l0,
            l1,
            coupling,
            steps=steps,
            newton_steps=newton_steps,
            keep_output=True,
        )
        rows.append(row)
        vectors.append(q)
        values.append(l)
    band_vectors = torch.stack(vectors)
    band_values = torch.stack(values)
    dense_vectors = sub.dense_panel_backtransform(
        band_vectors[:dense_count].contiguous(),
        panels,
        precision="highest",
    )
    native_vectors = band_vectors[dense_count:]
    native_input = exact[native].contiguous()
    dense_values = (dense_vectors * (dense @ dense_vectors)).sum(dim=1)
    dense_values, dense_order = dense_values.sort(dim=1)
    dense_vectors = torch.gather(
        dense_vectors,
        2,
        dense_order[:, None, :].expand(-1, 1024, -1),
    )
    native_values = (
        native_vectors * (native_input @ native_vectors)
    ).sum(dim=1)
    native_values, native_order = native_values.sort(dim=1)
    native_vectors = torch.gather(
        native_vectors,
        2,
        native_order[:, None, :].expand(-1, 1024, -1),
    )
    exact_vectors = torch.empty_like(exact)
    exact_values = torch.empty(
        (exact.shape[0], 1024), device=exact.device
    )
    exact_vectors[~native] = dense_vectors
    exact_values[~native] = dense_values
    exact_vectors[native] = native_vectors
    exact_values[native] = native_values
    final_check = check_implementation(exact, (exact_vectors, exact_values))
    torch.cuda.synchronize()
    result = {
        "steps": steps,
        "newton_steps": newton_steps,
        "band_rows": rows,
        "band_passes": sum(bool(row["checker"][0]) for row in rows),
        "band_count": len(rows),
        "all_band_pass": all(
            row["checker"][0] and row["finite"] for row in rows
        ),
        "exact31_checker": list(final_check),
        "exact31_finite": finite((exact_vectors, exact_values)),
        "wall_milliseconds": (time.perf_counter() - begin) * 1.0e3,
    }
    result["all_pass"] = bool(
        result["all_band_pass"]
        and result["exact31_checker"][0]
        and result["exact31_finite"]
    )
    emit(
        f"exact31 steps={steps:02d} newton={newton_steps} "
        f"band={result['band_passes']}/31 "
        f"final={result['exact31_checker'][0]}"
    )
    del exact_vectors, exact_values
    return result


@torch.no_grad()
def main() -> None:
    env_start = environment("start")
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    index = torch.arange(1024, device=band.device)
    keep = (index[:, None] - index[None, :]).abs() <= 32
    truncated = torch.where(keep[None], band, 0.0)
    dense_count = dense.shape[0]

    screens = {}
    for steps in STEPS:
        for newton_steps in NEWTON_STEPS:
            watchdog(f"screen_{steps}_{newton_steps}")
            row = screen_schedule(
                truncated,
                dense_count,
                q0,
                q1,
                l0,
                l1,
                coupling,
                steps=steps,
                newton_steps=newton_steps,
            )
            screens[schedule_name(steps, newton_steps)] = row

    selected_winners = sorted(
        (
            (row["steps"], row["newton_steps"])
            for row in screens.values()
            if row["all_pass"]
        ),
        key=lambda value: (value[0], value[1]),
    )
    exact31_trials = []
    minimum_winner = None
    for steps, newton_steps in selected_winners:
        watchdog(f"exact31_{steps}_{newton_steps}")
        trial = exact31_schedule(
            exact,
            native,
            dense,
            panels,
            truncated,
            q0,
            q1,
            l0,
            l1,
            coupling,
            steps=steps,
            newton_steps=newton_steps,
        )
        exact31_trials.append(trial)
        if trial["all_pass"]:
            minimum_winner = {
                "steps": steps,
                "newton_steps": newton_steps,
            }
            break

    environment_check = environment("finish")
    if minimum_winner is None:
        decision = "NO_CORRECT_SCHEDULE_THROUGH_38"
        conclusion = "No screened schedule is correct on exact31."
    elif minimum_winner["steps"] <= 30:
        decision = "ROOT_SCHEDULE_LE30_PROVEN"
        conclusion = (
            f"Exact31 passes with {minimum_winner['steps']} FP64 bisection "
            f"steps and {minimum_winner['newton_steps']} safeguarded Newton step."
        )
    elif minimum_winner["steps"] == 38:
        decision = "STEP38_NECESSARY_IN_SCREENED_GRID"
        conclusion = (
            "All smaller screened FP64 root schedules fail difficult rows or "
            "exact31; 38 steps is necessary in this grid."
        )
    else:
        decision = "STEP34_MINIMUM_IN_SCREENED_GRID"
        conclusion = (
            "The <=30 schedules fail, while 34 steps is sufficient on exact31."
        )

    result = {
        "experiment": "E771 E765 FP64 root schedule",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "environment_finish": environment_check,
        "algorithm_invariants": {
            "root_precision": "FP64",
            "root_bisection_steps": list(STEPS),
            "safeguarded_newton_steps": list(NEWTON_STEPS),
            "pole_aware_deflation": "E765 unchanged",
            "adaptive_pole_scale": 1.0e-5,
            "adaptive_weight_scale": 3.0e-6,
            "post_root_vector_reconstruction": "E765 FP64 secular null vector",
            "post_root_polar_precision": "FP32",
            "post_root_polar_steps": 4,
            "secondary_streams": False,
        },
        "e773_economic_budget_ms": {
            "merge_before_secular": 29.159,
            "production_exact31": 43.194,
            "complete_secular_stage_ceiling_for_5ms_parent_saving": 9.03,
            "complete_secular_stage_ceiling_for_10ms_parent_saving": 4.03,
            "scope": "roots + vectors + FP32 polar; excludes pre-merge work",
        },
        "counts": {
            "exact": int(exact.shape[0]),
            "dense_reduced": int(dense_count),
            "native_band": int(native.sum()),
        },
        "difficult_rows": list(DIFFICULT_ROWS),
        "screens": screens,
        "selected_winners": [
            {"steps": steps, "newton_steps": newton}
            for steps, newton in selected_winners
        ],
        "exact31_trials": exact31_trials,
        "minimum_winner": minimum_winner,
        "minimum_winner_kernelizable_workload": (
            None
            if minimum_winner is None
            else kernelizable_workload(
                steps=minimum_winner["steps"],
                newton_steps=minimum_winner["newton_steps"],
                matrices=int(exact.shape[0]),
            )
        ),
        "decision": decision,
        "conclusion": conclusion,
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    emit(f"decision={decision} minimum_winner={minimum_winner}")
    write_log()


if __name__ == "__main__":
    main()
