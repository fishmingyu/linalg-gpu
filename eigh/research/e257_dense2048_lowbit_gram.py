"""Use low-bit inputs only for early dense2048 CQR Gram products."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


CONFIGS = (
    ("baseline", (), ()),
    ("root_first", (0,), ()),
    ("root_first2", (0, 1), ()),
    ("child_first", (), (0,)),
    ("child_first2", (), (0, 1)),
    ("child_all", (), (0, 1, 2)),
    ("root_child_first", (0,), (0,)),
)


@torch.no_grad()
def lowbit_cqr(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    inverse_precision = kwargs.get("inverse_precision", "highest")
    result = matrix
    rank = matrix.shape[-1]
    eye = torch.eye(rank, device=matrix.device).expand(matrix.shape[0], -1, -1)
    for pass_index in range(passes):
        half = result.half()
        gram = torch.bmm(half.mT, half, out_dtype=torch.float32)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram = gram + pass_ridge * scale[:, None, None] * eye
        lower = torch.linalg.cholesky(gram)
        result = sub.block_inverse_triangular_solve(
            result, lower, precision=inverse_precision
        )
    return result


@torch.no_grad()
def lowbit_cqr512(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    result = matrix
    for pass_index in range(passes):
        half = result.half()
        gram = torch.bmm(half.mT, half, out_dtype=torch.float32)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = sub._e084_solve512(
            result, sub._e084_factor512(gram, pass_ridge)
        )
    return result


def orthogonalizer(root_lowbit, child_lowbit):
    root_calls = 0
    child_calls = 0

    def apply(matrix: torch.Tensor, **kwargs):
        nonlocal root_calls, child_calls
        rank = matrix.shape[-1]
        if rank == 1024:
            index = root_calls
            root_calls += 1
            if index in root_lowbit:
                return lowbit_cqr(matrix, **kwargs)
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            index = child_calls
            child_calls += 1
            if index in child_lowbit:
                return lowbit_cqr512(matrix, **kwargs)
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return apply


@torch.no_grad()
def solve(data, root_lowbit, child_lowbit):
    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalizer(root_lowbit, child_lowbit),
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )


def timed(function, repeats=7, warmup=2):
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
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    passing = []
    for name, root_lowbit, child_lowbit in CONFIGS:
        try:
            median, samples, output = timed(
                lambda root_lowbit=root_lowbit, child_lowbit=child_lowbit: solve(
                    data, root_lowbit, child_lowbit
                )
            )
            good, message = check_implementation(data, output)
            print(
                f"config={name:16s} median_ms={median:.6f} samples={samples} "
                f"correct={good} {message}",
                flush=True,
            )
            if good:
                passing.append((median, name, root_lowbit, child_lowbit))
        except Exception as error:
            print(f"config={name:16s} error={type(error).__name__}: {error}")

    baseline = next(row for row in passing if row[1] == "baseline")
    improved = [row for row in passing if row[0] < 0.98 * baseline[0]]
    candidates = [min(improved)] if improved else []
    for _, name, root_lowbit, child_lowbit in candidates:
        failures = 0
        for index in range(12):
            seed = benchmark_input_seed(224466 + 7919 * index)
            matrix = generate_input(8, 2048, 1, seed, "dense")
            output = solve(matrix, root_lowbit, child_lowbit)
            good, message = check_implementation(matrix, output)
            print(
                f"fuzz config={name:16s} seed={seed} correct={good} {message}",
                flush=True,
            )
            failures += int(not good)
        print(f"fuzz_summary config={name} failures={failures}/12", flush=True)


if __name__ == "__main__":
    main()
