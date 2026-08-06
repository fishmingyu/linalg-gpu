"""Compare geometric n352 magnitude leaf against shared exact solvers."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def projected_leaf(data: torch.Tensor):
    batch, n, _ = data.shape
    rank, padded = 352, 384
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    basis = data @ (data @ eye[:, :, :rank])
    torch.set_float32_matmul_precision("highest")
    basis = sub.cholesky_orthonormalize(
        basis,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-7,
        inverse_precision="high",
    )
    torch.set_float32_matmul_precision("high")
    basis = data @ (data @ basis)
    torch.set_float32_matmul_precision("highest")
    seed = torch.empty((batch, n, padded), device=data.device)
    seed[:, :, :rank] = basis
    seed[:, :, rank:] = eye[:, :, rank:padded]
    complete = sub.compact_wy_orthogonalize_1024x384(
        None,
        seed,
        complete=True,
        newton_steps=1,
        newton_precision="high",
        paired_replay=True,
    )
    basis = complete[:, :, :rank]
    projected = basis.mT @ data @ basis
    torch.set_float32_matmul_precision(old)
    return projected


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
    alternatives = (
        ("magnitude", sub._e209_geometric_magnitude_split_n352),
        ("shared_e202", sub._e202_small_n352_eigh),
        ("owned_b32", sub.owned_eigh_n352),
    )
    passing = []
    for name, function in alternatives:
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
    baseline = alternatives[0][1]
    for _, name, function in sorted(passing)[:2]:
        if function is baseline:
            continue
        with patched(function):
            median, samples = timed(lambda: sub.custom_kernel(data))
            output = sub.custom_kernel(data)
        print(
            f"parent {name} median={median:.4f} samples={samples} "
            f"check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
