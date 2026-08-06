"""E1572: make n176 fast solve robust enough to remove its host guard.

Repeat the existing red-black adjacent MGS colors inside the solve CTA.  The
goal is to cover long tight-eigenvalue chains without a device-to-host branch.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import statistics
from pathlib import Path

import torch

import reference
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1572_n176_guardless_mgs.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
PASSES = (1, 2, 3, 4)
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def solve_kernel(passes: int):
    name = f"e1572_solve176_mgs{passes}"
    source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 88;")
        .replace(sub._E107_SOLVE160_NAME, name)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
        .replace("step < 24", "step < 23", 1)
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    old = "for (int parity = 0; parity < 2; ++parity) {"
    new = (
        f"for (int color_step = 0; color_step < {2 * passes}; ++color_step) {{\n"
        "    const int parity = color_step & 1;"
    )
    if source.count(old) != 1:
        raise RuntimeError("parallel MGS color loop changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def guardless(data: torch.Tensor, passes: int):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    solve_kernel(passes).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched(passes: int | None):
    original = sub._e185_guarded_n176_eigh
    if passes is not None:
        sub._e185_guarded_n176_eigh = lambda data: guardless(data, passes)
    try:
        yield
    finally:
        sub._e185_guarded_n176_eigh = original


@torch.no_grad()
def parent(data, passes):
    with patched(passes):
        return sub.custom_kernel(data)


def elapsed(data, passes):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = parent(data, passes); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, passes, pairs=80):
    for selected in (None, passes, passes, None):
        output = parent(data, selected); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (None, passes) if index % 2 == 0 else (passes, None)
        local = {}
        for selected in order:
            label = "production" if selected is None else "candidate"
            local[label] = elapsed(data, selected)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def specifications():
    specs = []
    for declared in (3321, 423011):
        specs.append((f"dense_seed_{declared}", 1, declared, "dense"))
        for rotation in ROTATIONS:
            specs.append((f"dense_seed_{declared}_rot_{rotation}", 1, _combine(declared, rotation), "dense"))
    common = (
        ("dense", 1), ("dense", 2), ("dense", 4), ("spectrum", 4),
        ("psd", 2), ("rankdef", 0), ("nearrank", 0), ("repeated", 0),
        ("clustered", 0), ("diagonal", 0), ("band", 0), ("rowscale", 0),
        ("mixed", 2),
    )
    for case_index, (case, cond) in enumerate(common):
        for seed in (117000 + case_index, 217000 + case_index):
            specs.append((f"{case}_cond{cond}_seed{seed}", cond, seed, case))
    for case_index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES)):
        specs.append((f"{case}_seed{317000 + case_index}", 0, 317000 + case_index, case))
    return specs


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    rows = {}
    for passes in PASSES:
        output = parent(data, passes)
        checked = list(check_implementation(data, output))
        rows[str(passes)] = {
            "checker": checked,
            "timing": paired(data, passes) if checked[0] else None,
        }
        del output
    eligible = [
        passes for passes in PASSES
        if rows[str(passes)]["checker"][0]
        and rows[str(passes)]["timing"]["paired_saving_median_ms"] >= 0.015
    ]
    selected = max(
        eligible,
        key=lambda passes: rows[str(passes)]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    result = {
        "experiment": "E1572 n176 guardless repeated red-black MGS",
        "source_sha256": EXPECTED,
        "rows": rows,
        "selected": selected,
        "checks": [],
    }
    if selected is not None:
        for label, cond, seed, case in specifications():
            local = generate_input(8, 176, cond, benchmark_input_seed(seed), case)
            output = parent(local, selected)
            result["checks"].append({
                "label": label,
                "checker": list(check_implementation(local, output)),
                "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
            })
            del local, output
    result["promote"] = bool(
        selected is not None
        and len(result["checks"]) == len(specifications())
        and all(row["checker"][0] and row["finite"] for row in result["checks"])
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
