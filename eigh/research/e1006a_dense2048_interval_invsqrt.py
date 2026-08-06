"""E1006a: interval-specific inverse square roots for all root checkpoints.

Candidate parent routing owns the explicit root power-loop checkpoint index and
the explicit asymmetric-high callsite.  It never dispatches from a global call
counter.  Default CUDA queue only; synchronized wall-clock timing.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1006a_dense2048_root_cqr_capture as capture_base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006a_dense2048_interval_invsqrt_5d7b5c06.json"
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_HIGH = sub._dense2048_minimax4_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907)

# Explicitly owned root checkpoints.  alpha_scale multiplies mean(diag(G));
# initial_square is Z0^2; beta values define I + E/2 + beta_k E^2.
SCHEDULES = {
    "root_low_0": {
        "alpha_scale": 4.1,
        "initial_square": 1.39507071,
        "beta": (
            1.47174897,
            1.46393031,
            1.45617974,
            1.39374043,
            1.13643582,
            0.64699501,
            0.36877402,
        ),
        "scalar_interval": (1.1e-5, 0.96),
        "scalar_max_residual": 7.55e-7,
    },
    "root_low_1": {
        "alpha_scale": 3.6,
        "initial_square": 1.49822055,
        "beta": (
            5.84849630,
            0.08566729,
            0.99543687,
            0.34096776,
            0.37504056,
        ),
        "scalar_interval": (1.45e-3, 0.96),
        "scalar_max_residual": 2.03e-13,
    },
    "root_high_3step": {
        "alpha_scale": 2.05,
        "initial_square": 1.50252134,
        "beta": (5.39730255, 0.09557814, 0.68698699),
        "scalar_interval": (2.75e-3, 0.96),
        "scalar_max_residual": 3.07e-2,
    },
}


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def interval_invsqrt(value: torch.Tensor, schedule_name: str) -> torch.Tensor:
    schedule = SCHEDULES[schedule_name]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = value.mT @ value
        batch, rank, _ = gram.shape
        identity = torch.eye(
            rank, device=value.device, dtype=value.dtype
        ).expand(batch, -1, -1)
        alpha = schedule["alpha_scale"] * gram.diagonal(
            dim1=-2, dim2=-1
        ).mean(dim=-1, keepdim=True)
        operator = gram / alpha[:, :, None]
        inverse_root = identity * schedule["initial_square"] ** 0.5
        for coefficient in schedule["beta"]:
            inner = operator @ inverse_root
            error = torch.baddbmm(
                identity, inverse_root, inner, beta=1.0, alpha=-1.0
            )
            factor = torch.baddbmm(
                error,
                error,
                error,
                beta=0.5,
                alpha=coefficient,
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            product = inverse_root @ factor
            inverse_root = torch.lerp(product, product.mT, 0.5)
        inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


def production(value, label, kwargs):
    if label == "root_high":
        return ORIGINAL_HIGH(value)
    return ORIGINAL_CQR(value, **kwargs)


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired_stage(value, label, kwargs, schedule_name, pairs=16):
    functions = {
        "production": lambda: production(value, label, kwargs),
        "candidate": lambda: interval_invsqrt(value, schedule_name),
    }
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = synchronized_ms(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def quality(value, label, kwargs, schedule_name):
    outputs = {
        "production": production(value, label, kwargs),
        "candidate": interval_invsqrt(value, schedule_name),
    }
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    identity = torch.eye(value.shape[-1], device=value.device).expand(
        value.shape[0], -1, -1
    )
    result = {}
    for name, output in outputs.items():
        error = output.mT @ output - identity
        result[name] = {
            "finite": bool(torch.isfinite(output).all().item()),
            "orth_scaled_fro_max": float(
                (error.norm(dim=(-2, -1)) / value.shape[-1] ** 0.5).max()
            ),
            "orth_max_abs": float(error.abs().max()),
        }
    torch.set_float32_matmul_precision("high")
    gram = value.mT @ value
    eigenvalues = torch.linalg.eigvalsh(gram)
    torch.set_float32_matmul_precision(previous)
    result["tf32_gram"] = {
        "lambda_min": float(eigenvalues[:, 0].min()),
        "lambda_max": float(eigenvalues[:, -1].max()),
        "positive": bool((eigenvalues[:, 0] > 0).all().item()),
    }
    return result


def explicit_root_finish(schedule_map):
    """Create a route-owned finish; checkpoint is the lexical loop index."""

    @torch.no_grad()
    def finish(matrix, eye, low_projector, low, **kwargs):
        if matrix.shape[-1] != 2048:
            return ORIGINAL_FINISH(matrix, eye, low_projector, low, **kwargs)
        required = {
            "range_iterations": 8,
            "reorthogonalize_every": 4,
            "power_range_iteration": True,
            "high_iterations": 1,
            "direct_complement": False,
            "normalize_high": False,
            "complete_qr": False,
            "minimax_high_checkpoint": True,
        }
        for key, expected in required.items():
            if kwargs[key] != expected:
                raise RuntimeError(f"root route drift: {key}={kwargs[key]}")
        orthogonalize_fn = kwargs["orthogonalize_fn"]
        operator = low_projector
        power = 1
        while power < kwargs["reorthogonalize_every"]:
            operator = operator @ operator
            power *= 2
        checkpoints = (
            kwargs["range_iterations"] // kwargs["reorthogonalize_every"]
        )
        for checkpoint in range(checkpoints):
            low = operator @ low
            owner = f"root_low_{checkpoint}"
            if owner in schedule_map:
                low = interval_invsqrt(low, schedule_map[owner])
            else:
                low = orthogonalize_fn(
                    low,
                    passes=1,
                    ridge=1.0e-6,
                    final_ridge=1.0e-8,
                    inverse_precision="highest",
                )
        rank = low.shape[-1]
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        torch.set_float32_matmul_precision(previous)
        if "root_high" in schedule_map:
            high = interval_invsqrt(high, schedule_map["root_high"])
        else:
            high = ORIGINAL_HIGH(high)
        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ matrix @ basis
        children = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()
        return basis, children

    return finish


@contextlib.contextmanager
def patched_parent(schedule_map):
    sub._asymmetric_split_finish = explicit_root_finish(schedule_map)
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


@torch.no_grad()
def parent_call(data, schedule_map):
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        route_context = (
            patched_parent(schedule_map)
            if schedule_map
            else contextlib.nullcontext()
        )
        with route_context:
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def parent_elapsed(data, schedule_map):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = parent_call(data, schedule_map)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed, exact


def paired_parent(data, schedule_map, pairs=20):
    for mapping in ({}, schedule_map, schedule_map, {}):
        output, _ = parent_call(data, mapping)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings, fallback = [], []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            mapping = {} if name == "production" else schedule_map
            row[name], exact = parent_elapsed(data, mapping)
            samples[name].append(row[name])
            if name == "candidate":
                fallback.append(exact["rows"])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "candidate_fallback_rows": fallback,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def seed_gate(schedule_map):
    rows = []
    for rotation in (None,) + ROTATIONS:
        data = matrix_for(rotation)
        output, exact = parent_call(data, schedule_map)
        checked = list(check_implementation(data, output))
        rows.append(
            {
                "rotation": rotation,
                "checker": checked,
                "exact_n2048": exact,
                "passed": bool(checked[0] and exact["rows"] == 0),
            }
        )
        del data, output
    return rows


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    actual = matrix_for()
    captured = {}
    with capture_base.capture(captured):
        baseline = sub.custom_kernel(actual)
    result = {
        "experiment": "E1006a interval-specific root inverse sqrt",
        "source_sha256": observed,
        "default_queue_only": True,
        "route_ownership": (
            "explicit root loop checkpoint index and root-high lexical callsite"
        ),
        "baseline_checker": list(check_implementation(actual, baseline)),
        "schedules": SCHEDULES,
        "stage": {},
        "parents": {},
        "selected": None,
        "decision": "NO_GO",
    }
    del baseline
    stage_specs = (
        ("root_low_0", "root_low_0"),
        ("root_low_1", "root_low_1"),
        ("root_high", "root_high_3step"),
    )
    stage_survivors = []
    for label, schedule_name in stage_specs:
        item = captured[label]
        value, kwargs = item["value"], item["kwargs"]
        print("stage", label, schedule_name, flush=True)
        row = {
            "schedule": schedule_name,
            "quality": quality(value, label, kwargs, schedule_name),
            "timing": paired_stage(
                value, label, kwargs, schedule_name, pairs=16
            ),
        }
        row["stage_survivor"] = bool(
            row["quality"]["candidate"]["finite"]
            and row["quality"]["candidate"]["orth_scaled_fro_max"] <= 0.02
            and row["quality"]["tf32_gram"]["positive"]
            and row["timing"]["paired_saving_median_ms"] >= 0.20
            and row["timing"]["wins"] >= 12
        )
        result["stage"][label] = row
        if row["stage_survivor"]:
            stage_survivors.append(label)
        print(label, row, flush=True)
    del captured
    torch.cuda.empty_cache()

    candidate_maps = []
    for label in stage_survivors:
        schedule_name = result["stage"][label]["schedule"]
        candidate_maps.append((label, {label: schedule_name}))
    if len(stage_survivors) > 1:
        candidate_maps.append(
            (
                "combined",
                {
                    label: result["stage"][label]["schedule"]
                    for label in stage_survivors
                },
            )
        )
    promoted = []
    for name, schedule_map in candidate_maps:
        print("parent-screen", name, schedule_map, flush=True)
        seeds = seed_gate(schedule_map)
        row = {"schedule_map": schedule_map, "seed_gate": seeds}
        if all(seed["passed"] for seed in seeds):
            row["timing"] = paired_parent(actual, schedule_map, pairs=20)
            timing = row["timing"]
            row["promote"] = bool(
                timing["paired_saving_median_ms"] >= 0.25
                and timing["wins"] >= 15
                and not any(timing["candidate_fallback_rows"])
            )
        else:
            row["timing"] = None
            row["promote"] = False
        result["parents"][name] = row
        if row["promote"]:
            promoted.append(name)
        print(name, row, flush=True)
    if promoted:
        selected = max(
            promoted,
            key=lambda name: result["parents"][name]["timing"][
                "paired_saving_median_ms"
            ],
        )
        result["selected"] = selected
        result["decision"] = "PROMOTE_RESEARCH"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], "selected", result["selected"], flush=True)


if __name__ == "__main__":
    main()
