"""E1580: reduce n192 Sturm work only inside the certified mixed512 lowrank route."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1580_lowrank_n192_sturm_budget.json"
ORIGINAL_FACTORY = sub._e842_solve192_kernel
STEPS = (16, 18, 19, 20, 21, 22)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def solve_kernel(steps: int):
    name = f"e1580_solve192_step{steps}_parallel_mgs"
    source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 96;")
        .replace(sub._E107_SOLVE160_NAME, name)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
    )
    if source.count("step < 24") != 1:
        raise RuntimeError("Sturm anchor changed")
    source = source.replace("step < 24", f"step < {steps}", 1)
    source = sub._parallelize_n176_adjacent_mgs(source)
    anchor = """  const int tid = threadIdx.x;
  const int first_row = rank * HALF;"""
    wait = """  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;"""
    if source.count(anchor) != 1:
        raise RuntimeError("PDL readiness anchor changed")
    source = source.replace(anchor, wait, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(steps: int | None):
    sub._e842_solve192_kernel = (
        ORIGINAL_FACTORY if steps is None else lambda: solve_kernel(steps)
    )
    try:
        yield
    finally:
        sub._e842_solve192_kernel = ORIGINAL_FACTORY


@torch.no_grad()
def route_group(data):
    stats = sub._e153_fused_n512_stats(data)
    route = torch.empty((data.shape[0],), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route, counts, batch=data.shape[0], BLOCK=1024,
        num_warps=8, num_stages=1,
    )
    return data.index_select(0, (route == 0).nonzero().flatten()).contiguous()


@torch.no_grad()
def lowrank(data, steps=None):
    calls = []
    original_eigh = torch.linalg.eigh

    def traced(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        with patched(steps):
            output = sub._e212_mixed_lowrank512(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, calls


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timed(function, repeats):
    function()
    torch.cuda.synchronize()
    values = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(values), "samples_ms": values}


def paired(base, candidate, pairs):
    for function in (base, candidate, candidate, base):
        function()
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("production", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        row = {name: elapsed(function) for name, function in order}
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "production_median_ms": statistics.median(row["production"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "rows": rows,
    }


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    group = route_group(data)
    reference, reference_calls = lowrank(group)
    screens = {}
    for steps in STEPS:
        output, calls = lowrank(group, steps)
        checker = list(check_implementation(group, output))
        screens[str(steps)] = {
            "checker": checker,
            "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
            "fallback_calls": calls,
            "same_fallbacks": calls == reference_calls,
            "vectors_max_abs": float((reference[0] - output[0]).abs().amax()),
            "values_max_abs": float((reference[1] - output[1]).abs().amax()),
            "timing": timed(lambda s=steps: lowrank(group, s)[0], 6),
        }
        print(steps, checker[0], calls, screens[str(steps)]["timing"]["median_ms"], flush=True)
    safe = [
        steps for steps in STEPS
        if screens[str(steps)]["checker"][0]
        and screens[str(steps)]["finite"]
        and screens[str(steps)]["same_fallbacks"]
    ]
    selected = min(
        safe,
        key=lambda steps: screens[str(steps)]["timing"]["median_ms"],
    ) if safe else None
    final = None
    rotations = []
    if selected is not None:
        final = paired(
            lambda: lowrank(group)[0],
            lambda: lowrank(group, selected)[0],
            24,
        )
        if final["paired_saving_median_ms"] >= 0.08 and final["wins"] >= 15:
            for rotation in (17, 5907, 99173, 20260703, 3, 123, 271828):
                rotated = route_group(matrix(rotation))
                base_output, base_calls = lowrank(rotated)
                output, calls = lowrank(rotated, selected)
                row = {
                    "rotation": rotation,
                    "checker": list(check_implementation(rotated, output)),
                    "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
                    "base_fallbacks": base_calls,
                    "candidate_fallbacks": calls,
                }
                rotations.append(row)
                if not row["checker"][0] or not row["finite"] or calls != base_calls:
                    break
    robust = bool(rotations) and len(rotations) == 7 and all(
        row["checker"][0] and row["finite"]
        and row["candidate_fallbacks"] == row["base_fallbacks"]
        for row in rotations
    )
    decision = (
        "CONTINUE_PARENT" if robust else
        "NO_GO_ROTATIONS" if rotations else "NO_GO_STAGE"
    )
    result = {
        "experiment": "E1580 mixed512 lowrank n192 Sturm budget",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "shape": list(group.shape),
        "reference_checker": list(check_implementation(group, reference)),
        "reference_fallbacks": reference_calls,
        "screens": screens,
        "selected": selected,
        "final": final,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "selected": selected, "final": final, "rotations": rotations,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
