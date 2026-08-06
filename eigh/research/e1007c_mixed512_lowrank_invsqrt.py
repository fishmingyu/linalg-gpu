"""E1007c: replace one late mixed512-lowrank CQR by a matrix inverse root.

Research only.  The production submission is never edited.  Run against the
frozen module on GPU3 and the default CUDA queue.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007c_mixed512_lowrank_invsqrt_7417ba4a.json"
ORIGINAL128 = sub._rankdef_cqr128
ORIGINAL192 = sub._rankdef_cqr192
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703, 42424242, 314159265)
SCHEDULES = {
    "cqr128_newton1": ("128", 1.0, (0.0,)),
    "cqr128_quintic1": ("128", 1.0, (0.375,)),
    "cqr192_mm4": (
        "192", 1.33634625,
        (1.44951506, 1.35477029, 1.01066908, 0.34224671),
    ),
    "cqr192_mm5": (
        "192", 1.32627528,
        (1.44240730, 1.34940887, 1.01447565, 0.33953905, 0.37504871),
    ),
}


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


def lowrank_rows(data: torch.Tensor) -> torch.Tensor:
    return data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()


@torch.no_grad()
def inverse_root(matrix: torch.Tensor, name: str) -> torch.Tensor:
    route, initial_square, betas = SCHEDULES[name]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = matrix.mT @ matrix
        if route == "192":
            alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
                dim=-1, keepdim=True
            )
            result = matrix * (
                initial_square / alpha
            ).sqrt()[:, None, :]
            current_gram = gram * (
                initial_square / alpha
            )[:, :, None]
        else:
            result = matrix
            current_gram = gram
        rank = matrix.shape[-1]
        for index, beta in enumerate(betas):
            if index:
                current_gram = result.mT @ result
            error = -current_gram
            error.diagonal(dim1=-2, dim2=-1).add_(1.0)
            if beta:
                factor = torch.baddbmm(
                    error, error, error, beta=0.5, alpha=beta
                )
            else:
                factor = error.mul(0.5)
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            result = result @ factor
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(name: str):
    if name == "production":
        yield
        return
    names = name.split("+")
    routes = {SCHEDULES[part][0]: part for part in names}
    calls = {"128": 0, "192": 0}

    def cqr128(matrix, **kwargs):
        index = calls["128"]
        calls["128"] += 1
        if "128" in routes and index == 2:
            return inverse_root(matrix, routes["128"])
        return ORIGINAL128(matrix, **kwargs)

    def cqr192(matrix, **kwargs):
        index = calls["192"]
        calls["192"] += 1
        if "192" in routes and index == 2:
            return inverse_root(matrix, routes["192"])
        return ORIGINAL192(matrix, **kwargs)

    sub._rankdef_cqr128 = cqr128
    sub._rankdef_cqr192 = cqr192
    try:
        yield
    finally:
        sub._rankdef_cqr128 = ORIGINAL128
        sub._rankdef_cqr192 = ORIGINAL192


@torch.no_grad()
def capture(data: torch.Tensor):
    captured = {"128": [], "192": []}

    def cqr128(matrix, **kwargs):
        captured["128"].append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL128(matrix, **kwargs)

    def cqr192(matrix, **kwargs):
        captured["192"].append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL192(matrix, **kwargs)

    sub._rankdef_cqr128 = cqr128
    sub._rankdef_cqr192 = cqr192
    try:
        output = sub._e212_mixed_lowrank512(data)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_cqr128 = ORIGINAL128
        sub._rankdef_cqr192 = ORIGINAL192
    if len(captured["128"]) != 3 or len(captured["192"]) != 3:
        raise RuntimeError(f"unexpected call counts: {captured.keys()}")
    return output, captured


@torch.no_grad()
def lowrank_call(data: torch.Tensor, name: str):
    with patched(name):
        return sub._e212_mixed_lowrank512(data)


@torch.no_grad()
def parent(data: torch.Tensor, name: str, audit: bool = False):
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(name):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def measure(function, repeats: int = 16):
    for _ in range(4):
        output = function()
        del output
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def quality(function, rank: int):
    output = function()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = output.mT @ output
    torch.set_float32_matmul_precision(previous)
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    row_l1 = gram.abs().sum(dim=1).amax(dim=1)
    result = {
        "finite": bool(torch.isfinite(output).all().item()),
        "orth_l1_max": float(row_l1.max().item()),
        "orth_l1_median": float(row_l1.median().item()),
        "orth_fro_scaled_max": float(
            (gram.norm(dim=(-2, -1)) / rank**0.5).max().item()
        ),
    }
    del output, gram
    return result


def paired_parent(data, candidate: str, pairs: int = 24):
    for name in ("production", candidate, candidate, "production"):
        output, _ = parent(data, name)
        del output
    rows = []
    for index in range(pairs):
        order = ("production", candidate)
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = elapsed(lambda name=name: parent(data, name)[0])
        rows.append(row)
    savings = [row["production"] - row[candidate] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row[candidate] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    actual, _ = matrix_for()
    lowrank = lowrank_rows(actual)
    baseline, captured = capture(lowrank)
    stage = {}
    screens = {}
    for name, (route, _, _) in SCHEDULES.items():
        matrix, kwargs = captured[route][2]
        original = ORIGINAL128 if route == "128" else ORIGINAL192
        reference_fn = lambda original=original, matrix=matrix, kwargs=kwargs: original(
            matrix, **kwargs
        )
        candidate_fn = lambda matrix=matrix, name=name: inverse_root(matrix, name)
        stage[name] = {
            "reference": measure(reference_fn),
            "candidate": measure(candidate_fn),
            "reference_quality": quality(reference_fn, int(route)),
            "candidate_quality": quality(candidate_fn, int(route)),
        }
        stage[name]["saving_ms"] = (
            stage[name]["reference"]["median_ms"]
            - stage[name]["candidate"]["median_ms"]
        )
        output = lowrank_call(lowrank, name)
        checker = list(check_implementation(lowrank, output))
        screens[name] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
        }
        screens[name]["safe"] = bool(
            screens[name]["checker"][0] and screens[name]["finite"]
            and stage[name]["saving_ms"] >= 0.08
        )
        del output

    safe128 = [
        name for name, row in screens.items()
        if row["safe"] and SCHEDULES[name][0] == "128"
    ]
    safe192 = [
        name for name, row in screens.items()
        if row["safe"] and SCHEDULES[name][0] == "192"
    ]
    if safe128 and safe192:
        best128 = max(safe128, key=lambda name: stage[name]["saving_ms"])
        best192 = max(safe192, key=lambda name: stage[name]["saving_ms"])
        combined = f"{best128}+{best192}"
        output = lowrank_call(lowrank, combined)
        checker = list(check_implementation(lowrank, output))
        screens[combined] = {
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "safe": bool(
                checker[0]
                and torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
            "component_stage_saving_ms": (
                stage[best128]["saving_ms"]
                + stage[best192]["saving_ms"]
            ),
        }
        del output

    survivors = [name for name, row in screens.items() if row["safe"]]
    def expected_saving(name: str) -> float:
        return sum(stage[part]["saving_ms"] for part in name.split("+"))
    selected = max(
        survivors, key=expected_saving, default=None
    )
    actual_screen = None
    timing = None
    rotations = []
    decision = "NO_GO"
    if selected is not None:
        output, exact = parent(actual, selected, audit=True)
        actual_screen = {
            "checker": list(check_implementation(actual, output)),
            "exact": exact,
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
            ),
        }
        del output
        if actual_screen["checker"][0] and actual_screen["finite"]:
            timing = paired_parent(actual, selected)
            safe = bool(
                timing["paired_saving_median_ms"] >= 0.3
                and timing["wins"] >= 18
            )
            if safe:
                for rotation in ROTATIONS:
                    local, declared = matrix_for(rotation)
                    output, local_exact = parent(local, selected, audit=True)
                    checker = list(check_implementation(local, output))
                    row = {
                        "rotation": rotation,
                        "declared_seed": declared,
                        "checker": checker,
                        "exact": local_exact,
                        "passed": bool(
                            checker[0]
                            and local_exact["rows"] <= exact["rows"]
                        ),
                    }
                    rotations.append(row)
                    del local, output
                    if not row["passed"]:
                        safe = False
                        break
            if safe and len(rotations) == len(ROTATIONS):
                decision = "PROMOTE"

    result = {
        "experiment": "E1007c mixed512 lowrank late-CQR inverse root",
        "submission_sha256": observed,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "actual_lowrank_rows": int(lowrank.shape[0]),
        "baseline_lowrank_checker": list(check_implementation(lowrank, baseline)),
        "stage": stage,
        "screens": screens,
        "selected": selected,
        "actual_screen": actual_screen,
        "parent_timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
