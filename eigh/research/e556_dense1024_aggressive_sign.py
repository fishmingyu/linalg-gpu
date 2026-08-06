"""Generalized cubic sign iteration for the dense1024 recursive split."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_DENSE = sub.dense512_manual_eigh
SOURCE = inspect.getsource(ORIGINAL_SPLIT)
OLD = "sign, sign, square, beta=1.5, alpha=-0.5"
if SOURCE.count(OLD) != 2:
    raise RuntimeError(f"unexpected sign update count {SOURCE.count(OLD)}")


def compile_split(a: float):
    name = f"_e556_split_a{str(a).replace('.', '_')}"
    source = SOURCE.replace(
        "def spectral_split_fast_cholesky(", f"def {name}(", 1
    ).replace(
        OLD,
        f"sign, sign, square, beta={a!r}, alpha={1.0 - a!r}",
    )
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def policy(a: float, root: int, child: int):
    split = compile_split(a)

    def dense(*args, **kwargs):
        kwargs["root_sign"] = root
        kwargs["child_sign"] = child
        return ORIGINAL_DENSE(*args, **kwargs)

    sub.spectral_split_fast_cholesky = split
    sub.dense512_manual_eigh = dense
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub.dense512_manual_eigh = ORIGINAL_DENSE


@torch.no_grad()
def call(data: torch.Tensor, config):
    if config is None:
        return sub.custom_kernel(data)
    with policy(*config):
        return sub.custom_kernel(data)


def timed(function, repeats=11):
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
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    configs = (
        ("production", None),
        ("a1.6_6_7", (1.6, 6, 7)),
        ("a1.6_5_8", (1.6, 5, 8)),
        ("a1.6_5_7", (1.6, 5, 7)),
        ("a1.55_5_7", (1.55, 5, 7)),
    )
    for name, config in configs:
        try:
            median, samples = timed(lambda c=config: call(data, c))
            output = call(data, config)
            print(
                f"{name} median={median:.4f} samples={samples} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"{name} ERROR {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
