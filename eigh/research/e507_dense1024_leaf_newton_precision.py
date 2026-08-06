"""Ablate the n256 leaf polar correction in the dense1024 parent."""

from __future__ import annotations

import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


SOURCE = inspect.getsource(sub._e208_dense1024_leaf_eigh)
BLOCK = '''    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
'''
assert BLOCK in SOURCE


def compile_variant(name: str, replacement: str):
    source = SOURCE.replace(
        "def _e208_dense1024_leaf_eigh(", f"def {name}(", 1
    ).replace(BLOCK, replacement, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


SKIP = compile_variant("leaf_skip_newton", "")
TF32 = compile_variant(
    "leaf_tf32_newton", BLOCK.replace('"highest"', '"high"')
)


def call(data, function):
    original = sub._e208_dense1024_leaf_eigh
    sub._e208_dense1024_leaf_eigh = function
    try:
        return sub.custom_kernel(data)
    finally:
        sub._e208_dense1024_leaf_eigh = original


def timed(function, repeats=16):
    function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    variants = (
        ("production", sub._e208_dense1024_leaf_eigh),
        ("tf32", TF32),
        ("skip", SKIP),
    )
    for name, function in variants:
        median, samples, output = timed(lambda f=function: call(data, f))
        print(
            f"{name} median={median:.6f} samples={samples} "
            f"check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
