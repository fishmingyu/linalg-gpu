"""E689: tile sweep for the final FP32 n320 CQR right-TRSM."""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b"
ORIGINAL = sub._e083_trsm160
CONFIGS = (
    (16, 16, 256),
    (32, 8, 128), (32, 8, 256), (32, 8, 512),
    (32, 16, 128), (32, 16, 512),
    (32, 32, 128), (32, 32, 256), (32, 32, 512),
    (64, 8, 256), (64, 8, 512),
    (64, 16, 256), (64, 16, 512),
    (64, 32, 256), (64, 32, 512),
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel(rows: int, panel: int, threads: int):
    original_name = "right_trsm160_block16_rows32"
    name = f"e689_trsm160_r{rows}_p{panel}_t{threads}"
    marker = f'extern "C" __global__\nvoid {original_name}('
    source = sub._N160_FULL_CHOLESKY_SOURCE
    start = source.index(marker)
    source = "#include <cuda_runtime.h>\n" + source[start:]
    source = source.replace(original_name, name, 1)
    source = source.replace("constexpr int ROWS = 32;", f"constexpr int ROWS = {rows};", 1)
    source = source.replace("constexpr int PITCH = 33;", f"constexpr int PITCH = {rows + 1};", 1)
    source = source.replace("constexpr int PANEL = 16;", f"constexpr int PANEL = {panel};", 1)
    source = source.replace(
        "extern \"C\" __global__\nvoid " + name,
        f"extern \"C\" __global__ __launch_bounds__({threads}, 1)\nvoid " + name,
        1,
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix, lower, config):
    rows, panel, threads = config
    output = torch.empty_like(matrix)
    kernel(*config).launch(
        (matrix.shape[0], (matrix.shape[1] + rows - 1) // rows, 1),
        (threads, 1, 1),
        (matrix, lower, output, matrix.shape[0], matrix.shape[1]),
        shared_mem=160 * (rows + 1) * 4,
    )
    return output


def matrix_for(global_seed=None):
    declared = 1029 if global_seed is None else _combine(1029, global_seed)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture(matrix):
    values = []
    def wrapper(local, lower):
        values.append((local.clone(), lower.clone()))
        return ORIGINAL(local, lower)
    sub._e083_trsm160 = wrapper
    try:
        sub.custom_kernel(matrix); torch.cuda.synchronize()
    finally:
        sub._e083_trsm160 = ORIGINAL
    if len(values) != 2:
        raise RuntimeError(f"expected two final FP32 TRSMs, got {len(values)}")
    return values


@contextlib.contextmanager
def variant(config):
    sub._e083_trsm160 = (
        ORIGINAL if config is None else
        lambda matrix, lower: solve(matrix, lower, config)
    )
    try: yield
    finally: sub._e083_trsm160 = ORIGINAL


@torch.no_grad()
def parent(matrix, config):
    with variant(config):
        return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1: order = tuple(reversed(order))
        row = {name: elapsed(fn) for name, fn in order}
        a.append(row["old"]); b.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "old_ms": statistics.median(a), "new_ms": statistics.median(b),
        "saving_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings), "pairs": pairs,
        "old_samples": a, "new_samples": b, "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    captured = capture(actual)
    reference = [ORIGINAL(matrix, lower) for matrix, lower in captured]
    def stage(config):
        return [
            (ORIGINAL(matrix, lower) if config is None
             else solve(matrix, lower, config))
            for matrix, lower in captured
        ]
    rows = {}
    for config in CONFIGS:
        output = stage(config)
        bitwise = all(torch.equal(old, new) for old, new in zip(reference, output))
        maximum = max(float((old - new).abs().amax())
                      for old, new in zip(reference, output))
        timing = paired(lambda: stage(None),
                        lambda config=config: stage(config), 12)
        rows[str(config)] = {
            "bitwise": bitwise, "max_abs": maximum, "stage12": timing,
        }
        print(config, rows[str(config)], flush=True)
    eligible = [c for c in CONFIGS if rows[str(c)]["bitwise"]]
    best = max(eligible, key=lambda c: rows[str(c)]["stage12"]["saving_ms"])
    checks = []
    for seed in (None, 17, 5907, 99173, 20260703):
        local = matrix_for(seed)
        output = parent(local, best)
        checker = check_implementation(local, output)
        checks.append({"seed": seed, "checker": checker})
        print("check", seed, checker, flush=True)
        if not checker[0]: break
    parent32 = None
    if len(checks) == 5 and all(row["checker"][0] for row in checks):
        parent32 = paired(lambda: parent(actual, None),
                          lambda: parent(actual, best), 32)
        print("parent", parent32, flush=True)
    result = {
        "experiment": "E689 FP32 TRSM160 tiling",
        "source_hash": EXPECTED_HASH,
        "captured_shapes": [
            [list(matrix.shape), list(lower.shape)]
            for matrix, lower in captured
        ],
        "variants": rows, "best": list(best), "checks": checks,
        "parent32": parent32,
        "decision": "GO" if parent32 and parent32["saving_ms"] >= 0.15
        and parent32["wins"] >= 24 else "NO_GO",
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e689_trsm160_tiling.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
