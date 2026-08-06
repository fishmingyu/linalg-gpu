"""TF32 dense-panel replay followed by output-space polar repair for E549."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_BACK = sub.dense_panel_backtransform
ORIGINAL_OWNED = sub._e549_owned_exact1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770002
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_group(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return data[~(dense | clustered | repeated)].contiguous()


@torch.no_grad()
def tf32_backtransform(q, panels, *, precision="highest", polar_steps=0):
    n = q.shape[-1]
    for active_start, panel, triangular in reversed(panels):
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (q.shape[0], triton.cdiv(n, 32))
        ](
            q,
            panel,
            triangular,
            n,
            active_start,
            panel_rows,
            panel_rows * 32,
            0,
            panel_rows,
            32,
            0,
            32 * 32,
            0,
            panel_width=32,
            masked_support=False,
            projection_stages=2,
            block_rows=32,
            block_cols=32,
            use_tf32=True,
            num_warps=4,
            num_stages=2,
        )
    if polar_steps:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            for _ in range(polar_steps):
                gram = q.mT @ q
                gram.mul_(-0.5)
                gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                q = q @ gram
        finally:
            torch.set_float32_matmul_precision(previous)
    return q


@contextlib.contextmanager
def variant(polar_steps):
    if polar_steps is None:
        sub.dense_panel_backtransform = ORIGINAL_BACK
    else:
        sub.dense_panel_backtransform = (
            lambda q, panels, precision="highest": tf32_backtransform(
                q, panels, precision=precision, polar_steps=polar_steps
            )
        )
    try:
        yield
    finally:
        sub.dense_panel_backtransform = ORIGINAL_BACK


@torch.no_grad()
def stage(matrix, polar_steps):
    with variant(polar_steps):
        return ORIGINAL_OWNED(matrix)


@torch.no_grad()
def parent(matrix, polar_steps):
    with variant(polar_steps):
        return sub.custom_kernel(matrix)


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


def timed(function, repeats=12):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(functions, pairs):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = matrix_for()
    exact = exact_group(data)
    screens = {}
    best = None
    for steps in (0, 1, 2):
        output = stage(exact, steps)
        checker = check_implementation(exact, output)
        timing = timed(lambda steps=steps: stage(exact, steps))
        screens[str(steps)] = {"checker": checker, "timing": timing}
        print(steps, checker, timing, flush=True)
        if checker[0] and (
            best is None
            or timing["median_ms"] < screens[str(best)]["timing"]["median_ms"]
        ):
            best = steps
    result = {
        "experiment": "E655 E549 TF32 panel replay plus polar polish",
        "source_hash": EXPECTED_HASH,
        "exact_count": exact.shape[0],
        "screens": screens,
        "best_steps": best,
        "rotations": [],
        "parent32": None,
    }
    if best is not None:
        for seed in ROTATIONS:
            rotated = matrix_for(seed)
            output = parent(rotated, best)
            checker = check_implementation(rotated, output)
            result["rotations"].append({"seed": seed, "checker": checker})
            print(seed, checker, flush=True)
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] for row in result["rotations"])
    )
    if rotations_ok:
        result["parent32"] = paired(
            {
                "production": lambda: parent(data, None),
                "candidate": lambda: parent(data, best),
            },
            32,
        )
    result["promote"] = bool(
        rotations_ok
        and result["parent32"] is not None
        and result["parent32"]["paired_saving_ms"] > 0.2
        and result["parent32"]["wins"] >= 24
    )
    result["source_hash_after"] = source_hash()
    (ROOT / "results/e655_e549_tf32_panel_polish.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "best": best,
        "parent": result["parent32"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
