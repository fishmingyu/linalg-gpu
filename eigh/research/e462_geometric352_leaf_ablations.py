"""Correctness-gated sweep of geometric n352 leaf iteration/checkpoint budget."""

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


def make_candidate(kind: str):
    source = inspect.getsource(sub._e209_geometric_magnitude_split_n352)
    source = source.replace(
        "def _e209_geometric_magnitude_split_n352(",
        f"def e462_{kind}(",
        1,
    )
    if kind.startswith("sign"):
        iterations = int(kind[4:])
        source = source.replace(
            "_e202_n352_symmetric_sign(sign, 26)",
            f"_e202_n352_symmetric_sign(sign, {iterations})",
            1,
        )
    elif kind == "high_project_once":
        duplicate = '''        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )'''
        single = '''        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )'''
        if source.count(duplicate) != 1:
            raise RuntimeError("high projection template changed")
        source = source.replace(duplicate, single, 1)
    elif kind == "normalize_second_low":
        old = '''        low = operator @ low
        low = _e202_n352_cqr176(low)

        high_operator'''
        new = '''        low = operator @ low
        normalize_columns_(low)

        high_operator'''
        if source.count(old) != 1:
            raise RuntimeError("second low CQR template changed")
        source = source.replace(old, new, 1)
    elif kind == "normalize_initial_high":
        old = '''        high = _e202_n352_cqr176(high)
        torch.set_float32_matmul_precision("highest")'''
        new = '''        normalize_columns_(high)
        torch.set_float32_matmul_precision("highest")'''
        if source.count(old) != 1:
            raise RuntimeError("initial high CQR template changed")
        source = source.replace(old, new, 1)
    else:
        raise ValueError(kind)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[f"e462_{kind}"]


@contextmanager
def patched(function):
    original = sub._e209_geometric_magnitude_split_n352
    sub._e209_geometric_magnitude_split_n352 = function
    try:
        yield
    finally:
        sub._e209_geometric_magnitude_split_n352 = original


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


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
    rows = [("production", sub._e209_geometric_magnitude_split_n352)]
    for kind in (
        "sign25",
        "sign24",
        "sign22",
        "high_project_once",
        "normalize_second_low",
        "normalize_initial_high",
    ):
        rows.append((kind, make_candidate(kind)))

    passing = []
    for name, function in rows:
        try:
            median, samples = timed(lambda f=function: f(leaf))
            output = function(leaf)
            checked = check_implementation(leaf, output)
            print(
                f"leaf {name} median={median:.4f} samples={samples} "
                f"check={checked}",
                flush=True,
            )
            if checked[0]:
                passing.append((median, name, function))
        except Exception as error:
            torch.cuda.synchronize()
            print(f"leaf {name} ERROR {type(error).__name__}: {error}", flush=True)

    production_time = next(row[0] for row in passing if row[1] == "production")
    for median, name, function in sorted(passing):
        if name == "production" or median > 0.99 * production_time:
            continue
        with patched(function):
            parent_median, samples = timed(lambda: sub.custom_kernel(data))
            output = sub.custom_kernel(data)
        print(
            f"parent {name} median={parent_median:.4f} samples={samples} "
            f"check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
