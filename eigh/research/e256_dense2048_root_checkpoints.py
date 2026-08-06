"""Screen range/checkpoint reductions in the dense2048 recursive split."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


CONFIGS = (
    ("baseline", 8, 8, False, False),
    ("root4", 4, 8, False, False),
    ("child4", 8, 4, False, False),
    ("both4", 4, 4, False, False),
    ("root_skip0", 8, 8, True, False),
    ("child_skip0", 8, 8, False, True),
)


def orthogonalizer(skip_root0: bool, skip_child0: bool):
    root_calls = 0
    child_calls = 0

    def apply(matrix: torch.Tensor, **kwargs):
        nonlocal root_calls, child_calls
        rank = matrix.shape[-1]
        if rank == 1024:
            index = root_calls
            root_calls += 1
            if skip_root0 and index == 0:
                return sub.normalize_columns_(matrix)
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            index = child_calls
            child_calls += 1
            if skip_child0 and index == 0:
                return sub.normalize_columns_(matrix)
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return apply


@torch.no_grad()
def solve(data, root_range, child_range, skip_root0, skip_child0):
    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=root_range,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=child_range,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalizer(skip_root0, skip_child0),
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )


def timed(function, repeats=5, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(224466)
    data = generate_input(8, 2048, 1, seed, "dense")
    passing = []
    for name, root_range, child_range, skip_root0, skip_child0 in CONFIGS:
        try:
            median, samples, output = timed(
                lambda root_range=root_range, child_range=child_range,
                skip_root0=skip_root0, skip_child0=skip_child0: solve(
                    data, root_range, child_range, skip_root0, skip_child0
                )
            )
            good, message = check_implementation(data, output)
            print(
                f"config={name:11s} median_ms={median:.6f} samples={samples} "
                f"correct={good} {message}",
                flush=True,
            )
            if good:
                passing.append((median, name, root_range, child_range, skip_root0, skip_child0))
        except Exception as error:
            print(f"config={name:11s} error={type(error).__name__}: {error}", flush=True)

    baseline = next(row for row in passing if row[1] == "baseline")
    candidates = [row for row in passing if row[0] < 0.98 * baseline[0]]
    for _, name, root_range, child_range, skip_root0, skip_child0 in candidates:
        failures = 0
        for index in range(12):
            rotated_seed = benchmark_input_seed(224466 + 7919 * index)
            matrix = generate_input(8, 2048, 1, rotated_seed, "dense")
            output = solve(matrix, root_range, child_range, skip_root0, skip_child0)
            good, message = check_implementation(matrix, output)
            print(
                f"fuzz config={name:11s} seed={rotated_seed} correct={good} {message}",
                flush=True,
            )
            failures += int(not good)
        print(f"fuzz_summary config={name} failures={failures}/12", flush=True)


if __name__ == "__main__":
    main()
