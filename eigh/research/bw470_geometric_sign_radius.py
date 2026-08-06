"""Tighten the analytic n352 sign radius before deleting sign steps.

The geometric leaf knows its spectrum up to the Frobenius-derived leading
scale.  Production still applies a 1.2 safety multiplier to that exact bound,
which shrinks the split gap seen by Newton--Schulz.  This research-only sweep
checks whether a factor that remains inside the |x| < sqrt(3) convergence
domain can safely replace two sign iterations.
"""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e460_geometric352_leaf_alternatives import projected_leaf
from utils import clear_l2_cache


ORIGINAL = sub._e209_geometric_magnitude_split_n352


def make_candidate(factor: float, iterations: int):
    source = inspect.getsource(ORIGINAL)
    name = f"bw470_radius_{str(factor).replace('.', 'p')}_sign{iterations}"
    source = source.replace(
        "def _e209_geometric_magnitude_split_n352(", f"def {name}(", 1
    )
    old_radius = (
        "radius = torch.maximum(center, upper - center).clamp_min(1.0e-20) * 1.2"
    )
    new_radius = (
        "radius = torch.maximum(center, upper - center).clamp_min(1.0e-20) "
        f"* {factor!r}"
    )
    if source.count(old_radius) != 1:
        raise RuntimeError("geometric radius template changed")
    source = source.replace(old_radius, new_radius, 1)
    old_sign = "_e202_n352_symmetric_sign(sign, 26)"
    if source.count(old_sign) != 1:
        raise RuntimeError("geometric sign template changed")
    source = source.replace(
        old_sign, f"_e202_n352_symmetric_sign(sign, {iterations})", 1
    )
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def patched(function):
    sub._e209_geometric_magnitude_split_n352 = function
    try:
        yield
    finally:
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL


def timed(function, repeats: int = 9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


def checked_parent(data, function):
    with patched(function):
        parent = sub.custom_kernel(data)
        direct = sub._lowrank_geometric352_eigh(data)
    return check_implementation(data, parent), check_implementation(data, direct)


@torch.no_grad()
def main():
    variants = [("production", ORIGINAL)]
    for factor, iterations in (
        (1.0, 25),
        (0.9, 25),
        (0.85, 24),
        (0.8, 24),
        (0.75, 24),
        (0.8, 23),
        (0.75, 23),
    ):
        variants.append(
            (f"radius{factor:g}_sign{iterations}", make_candidate(factor, iterations))
        )

    actual = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    leaf = projected_leaf(actual)
    critical = generate_input(
        60, 1024, 0, 99173, "lapack_dense_geometric_spectrum"
    )
    result = {"variants": {}}
    passing = []
    for name, function in variants:
        row = result["variants"].setdefault(name, {})
        try:
            median, samples = timed(lambda f=function: f(leaf))
            leaf_output = function(leaf)
            row["leaf_median_ms"] = median
            row["leaf_samples_ms"] = samples
            row["leaf_check"] = check_implementation(leaf, leaf_output)
            row["actual_parent"], row["actual_direct"] = checked_parent(
                actual, function
            )
            row["critical_parent"], row["critical_direct"] = checked_parent(
                critical, function
            )
            row["passes_screen"] = all(
                check[0]
                for check in (
                    row["leaf_check"],
                    row["actual_parent"],
                    row["actual_direct"],
                    row["critical_parent"],
                    row["critical_direct"],
                )
            )
            if row["passes_screen"]:
                passing.append((median, name, function))
            print(name, row, flush=True)
        except Exception as error:
            torch.cuda.synchronize()
            row["error"] = f"{type(error).__name__}: {error}"
            print(name, row, flush=True)

    production = result["variants"]["production"]["leaf_median_ms"]
    useful = [item for item in passing if item[1] != "production" and item[0] < .99 * production]
    if useful:
        _, best_name, best = min(useful)
        samples = {"production": [], "candidate": [], "paired_delta_ms": []}
        for pair in range(32):
            order = (("production", ORIGINAL), ("candidate", best))
            if pair & 1:
                order = tuple(reversed(order))
            local = {}
            for label, function in order:
                clear_l2_cache()
                begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
                begin.record()
                with patched(function):
                    output = sub.custom_kernel(actual)
                end.record()
                end.synchronize()
                value = begin.elapsed_time(end)
                samples[label].append(value)
                local[label] = value
                del output
            samples["paired_delta_ms"].append(
                local["candidate"] - local["production"]
            )
        result["best"] = {
            "name": best_name,
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_delta_median_ms": statistics.median(samples["paired_delta_ms"]),
            "pairs_candidate_faster": sum(x < 0 for x in samples["paired_delta_ms"]),
            "samples": samples,
        }
    else:
        result["best"] = None

    path = Path("results/bw470_geometric_sign_radius.json")
    path.write_text(json.dumps(result, indent=2))
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
