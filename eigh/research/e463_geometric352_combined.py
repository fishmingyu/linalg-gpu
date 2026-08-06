"""Paired parent test for combined geometric n352 leaf budget reductions."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e460_geometric352_leaf_alternatives import projected_leaf
from utils import clear_l2_cache


def make_candidate(iterations: int, project_once: bool):
    name = f"e463_sign{iterations}_{int(project_once)}"
    source = inspect.getsource(sub._e209_geometric_magnitude_split_n352)
    source = source.replace(
        "def _e209_geometric_magnitude_split_n352(", f"def {name}(", 1
    )
    source = source.replace(
        "_e202_n352_symmetric_sign(sign, 26)",
        f"_e202_n352_symmetric_sign(sign, {iterations})",
        1,
    )
    if project_once:
        duplicate = '''        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )'''
        single = '''        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )'''
        source = source.replace(duplicate, single, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def patched(function):
    original = sub._e209_geometric_magnitude_split_n352
    sub._e209_geometric_magnitude_split_n352 = function
    try:
        yield
    finally:
        sub._e209_geometric_magnitude_split_n352 = original


def parent(data, function=None):
    if function is None:
        return sub.custom_kernel(data)
    with patched(function):
        return sub.custom_kernel(data)


def paired(data, function, pairs=20):
    for _ in range(3):
        parent(data)
        parent(data, function)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate", "production"
        )
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = parent(data, function if name == "candidate" else None)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    medians = {key: statistics.median(value) for key, value in samples.items()}
    return medians, samples


@torch.no_grad()
def main():
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    leaf = projected_leaf(data)
    for iterations, project_once in ((24, True), (23, True), (23, False)):
        function = make_candidate(iterations, project_once)
        leaf_output = function(leaf)
        leaf_check = check_implementation(leaf, leaf_output)
        print(
            f"config=({iterations},{project_once}) leaf={leaf_check}",
            flush=True,
        )
        if not leaf_check[0]:
            continue
        medians, samples = paired(data, function)
        output = parent(data, function)
        print(
            f"config=({iterations},{project_once}) medians={medians} "
            f"speedup={medians['production']/medians['candidate']:.5f} "
            f"samples={samples} parent={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
