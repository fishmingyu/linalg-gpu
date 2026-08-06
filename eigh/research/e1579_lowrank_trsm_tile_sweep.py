"""E1579: sweep RHS-row tiling for the current lowrank n128/n192 TRSMs."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1579_lowrank_trsm_tile_sweep.json"
ORIGINAL128 = sub._rankdef_right_solve128
ORIGINAL192 = sub._rankdef_right_solve192
CONFIGS = (
    ("n128_r16_t128", 128, 16, 128, 32),
    ("n128_r64_t128", 128, 64, 128, 32),
    ("n128_r64_t256", 128, 64, 256, 32),
    ("n128_r128_t128", 128, 128, 128, 32),
    ("n128_r128_t256", 128, 128, 256, 32),
    ("n192_r16_t128", 192, 16, 128, 16),
    ("n192_r16_t256", 192, 16, 256, 16),
    ("n192_r64_t128", 192, 64, 128, 16),
    ("n192_r64_t256", 192, 64, 256, 16),
    ("n192_r64_t512", 192, 64, 512, 16),
    ("n192_r128_t128", 192, 128, 128, 16),
    ("n192_r128_t256", 192, 128, 256, 16),
    ("n192_r64_t256_p32", 192, 64, 256, 32),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel(label: str, n: int, tile_rows: int, threads: int, panel: int):
    name = f"e1579_trsm{n}_p{panel}_r{tile_rows}_t{threads}"
    source = sub._N160_FULL_CHOLESKY_SOURCE
    source = source.replace("constexpr int N = 160;", f"constexpr int N = {n};")
    source = source.replace("constexpr int ROWS = 32;", f"constexpr int ROWS = {tile_rows};")
    source = source.replace("constexpr int PITCH = 33;", f"constexpr int PITCH = {tile_rows + 1};")
    if panel != 16:
        source = source.replace("constexpr int PANEL = 16;", f"constexpr int PANEL = {panel};")
    source = source.replace("right_trsm160_block16_rows32", name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve_factory(config):
    label, n, tile_rows, threads, panel = config

    @torch.no_grad()
    def solve(matrix, lower):
        output = torch.empty_like(matrix)
        rows = matrix.shape[1]
        kernel(*config).launch(
            (matrix.shape[0], (rows + tile_rows - 1) // tile_rows, 1),
            (threads, 1, 1),
            (matrix, lower, output, matrix.shape[0], rows),
            shared_mem=n * (tile_rows + 1) * 4,
        )
        return output

    solve.__name__ = label
    return solve


CANDIDATES = {config[0]: (config[1], solve_factory(config)) for config in CONFIGS}


@contextmanager
def patched(label128=None, label192=None):
    sub._rankdef_right_solve128 = (
        ORIGINAL128 if label128 is None else CANDIDATES[label128][1]
    )
    sub._rankdef_right_solve192 = (
        ORIGINAL192 if label192 is None else CANDIDATES[label192][1]
    )
    try:
        yield
    finally:
        sub._rankdef_right_solve128 = ORIGINAL128
        sub._rankdef_right_solve192 = ORIGINAL192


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
def lowrank(data, label128=None, label192=None):
    with patched(label128, label192):
        return sub._e212_mixed_lowrank512(data)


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


def samples(function, repeats):
    function()
    torch.cuda.synchronize()
    values = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(values), "samples_ms": values}


def paired(functions, pairs):
    names = tuple(functions)
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    values = {name: [] for name in names}
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        for name in order:
            values[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(values["production"], values["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in values.items()},
        "samples_ms": values,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    group = route_group(data)
    reference = lowrank(group)
    baseline = samples(lambda: lowrank(group), 8)
    screens = {}
    for label, (n, _) in CANDIDATES.items():
        labels = (label, None) if n == 128 else (None, label)
        output = lowrank(group, *labels)
        equality = {
            "vectors": bool(torch.equal(reference[0], output[0])),
            "values": bool(torch.equal(reference[1], output[1])),
            "vectors_max_abs": float((reference[0] - output[0]).abs().amax()),
            "values_max_abs": float((reference[1] - output[1]).abs().amax()),
        }
        check = list(check_implementation(group, output))
        timing = samples(lambda a=labels: lowrank(group, *a), 6)
        screens[label] = {"equality": equality, "checker": check, "timing": timing}
        print(label, equality["vectors"], timing["median_ms"], flush=True)
    best128 = min(
        (label for label, (n, _) in CANDIDATES.items() if n == 128),
        key=lambda label: screens[label]["timing"]["median_ms"],
    )
    best192 = min(
        (label for label, (n, _) in CANDIDATES.items() if n == 192),
        key=lambda label: screens[label]["timing"]["median_ms"],
    )
    combined = lowrank(group, best128, best192)
    combined_check = list(check_implementation(group, combined))
    combined_equal = bool(torch.equal(reference[0], combined[0]) and torch.equal(reference[1], combined[1]))
    final = paired(
        {
            "production": lambda: lowrank(group),
            "candidate": lambda: lowrank(group, best128, best192),
        },
        24,
    )
    decision = (
        "CONTINUE_PARENT"
        if combined_equal and combined_check[0]
        and final["paired_saving_median_ms"] >= 0.10 and final["wins"] >= 15
        else "NO_GO"
    )
    result = {
        "experiment": "E1579 lowrank TRSM tile sweep",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "shape": list(group.shape),
        "baseline": baseline,
        "screens": screens,
        "selected": {"n128": best128, "n192": best192},
        "combined_equal": combined_equal,
        "combined_checker": combined_check,
        "combined_timing": final,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "selected": result["selected"], "combined_equal": combined_equal,
        "combined_checker": combined_check, "combined_timing": final,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
