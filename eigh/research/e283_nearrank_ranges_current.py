"""Ablate complete P^4+CQR checkpoints in the current nearrank recursion."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def make_variant():
    source = inspect.getsource(sub.nearrank_positive768_candidate)
    source = source.replace(
        "def nearrank_positive768_candidate(\n"
        "    matrix: torch.Tensor,\n"
        "    *,\n"
        "    split_fn=None,\n"
        "    low_precision_sign: bool = False,\n"
        ")",
        "def _e283_positive768(\n"
        "    matrix: torch.Tensor, *, split_fn=None,\n"
        "    low_precision_sign: bool = False, root_range: int = 10,\n"
        "    child_range: int = 24, grand_range: int = 20,\n"
        ")",
    )
    source = source.replace("range_iterations=10,", "range_iterations=root_range,", 1)
    source = source.replace("range_iterations=24,", "range_iterations=child_range,", 1)
    source = source.replace("range_iterations=20,", "range_iterations=grand_range,", 1)
    exec(source, sub.__dict__)
    return sub.__dict__["_e283_positive768"]


VARIANT = make_variant()


@contextmanager
def configured(root: int, child: int, grand: int):
    original = sub.nearrank_positive768_candidate
    sub.nearrank_positive768_candidate = (
        lambda matrix, split_fn=None, low_precision_sign=False: VARIANT(
            matrix,
            split_fn=split_fn,
            low_precision_sign=low_precision_sign,
            root_range=root,
            child_range=child,
            grand_range=grand,
        )
    )
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = original


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main() -> None:
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    configs = (
        ("base", 10, 24, 20),
        ("grand16", 10, 24, 16),
        ("child20", 10, 20, 20),
        ("child20_grand16", 10, 20, 16),
        ("root9", 9, 24, 20),
    )
    for name, root, child, grand in configs:
        with configured(root, child, grand):
            direct = sub._nearrank1024_eigh(
                data,
                low_precision_projector=False,
                low_precision_sign=True,
            )
            direct_good = check_implementation(data, direct)
            median, samples, output = timed(lambda: sub.custom_kernel(data))
        print(
            f"variant={name} ranges=({root},{child},{grand}) "
            f"median_ms={median:.6f} samples={samples} "
            f"direct={direct_good} guarded={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
