"""Split dense2048 root CQR into Gram, POTRF, and owned right solve."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def main() -> None:
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    records = []
    root_call = 0

    def mark(name, call, start, end):
        records.append((name, call, start, end))

    def orthogonalize(matrix: torch.Tensor, **kwargs):
        nonlocal root_call
        rank = matrix.shape[-1]
        if rank != 1024:
            if rank == 512:
                return sub._e084_cholesky_orthonormalize512(
                    matrix, gram_precision="high", **kwargs
                )
            return sub.cholesky_orthonormalize(matrix, **kwargs)

        call = root_call
        root_call += 1
        passes = int(kwargs.get("passes", 2))
        ridge = float(kwargs.get("ridge", 1.0e-5))
        final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
        inverse_precision = kwargs.get("inverse_precision", "highest")
        result = matrix
        eye = torch.eye(rank, device=matrix.device).expand(matrix.shape[0], -1, -1)
        for pass_index in range(passes):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("high")
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
            end.record()
            mark("gram", call, start, end)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
            shifted = gram + pass_ridge * scale[:, None, None] * eye
            end.record()
            mark("ridge", call, start, end)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            lower = torch.linalg.cholesky(shifted)
            end.record()
            mark("potrf", call, start, end)

            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = sub.block_inverse_triangular_solve(
                result, lower, precision=inverse_precision
            )
            end.record()
            mark("right_solve", call, start, end)
        return result

    # Warm every lazy kernel/library plan before attributing CUDA-event time.
    sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize,
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )
    torch.cuda.synchronize()
    records.clear()
    root_call = 0

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize,
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )
    end.record()
    end.synchronize()
    good, message = check_implementation(data, output)
    print(f"total_ms={start.elapsed_time(end):.6f} correct={good} {message}")
    totals = {}
    for name, call, begin, finish in records:
        elapsed = begin.elapsed_time(finish)
        totals[name] = totals.get(name, 0.0) + elapsed
        print(f"root_call={call} phase={name:12s} ms={elapsed:.6f}")
    print(f"phase_totals_ms={totals}")


if __name__ == "__main__":
    main()
