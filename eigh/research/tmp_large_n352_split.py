"""Research-only stable variants of the projected geometric n352 split."""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


@torch.no_grad()
def split_fp32(
    data: torch.Tensor,
    lanczos_stats,
    *,
    sign_steps: int,
    power: int,
    radius_scale: float,
):
    batch, n, _ = data.shape
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    _, lower, upper = lanczos_stats
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * radius_scale
    sign = (data - center[:, None, None] * eye) / radius[:, None, None]
    for _ in range(sign_steps):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    operator = 0.5 * (eye - sign)
    for _ in range(power):
        operator = operator @ operator
    low = operator[:, :, :rank].contiguous()
    low = sub._cholesky_orthonormalize_cuda176(
        low, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    low = operator @ low
    low = sub._cholesky_orthonormalize_cuda176(
        low, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
    high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
    torch.set_float32_matmul_precision(previous)
    high = sub._cholesky_orthonormalize_cuda176(
        high, passes=1, ridge=1.0e-6, final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return basis, children


def timings(fn, repeat=8):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(repeat):
        a = torch.cuda.Event(True); b = torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        values.append(a.elapsed_time(b))
    return values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=7)
    p.add_argument("--power", type=int, default=2)
    p.add_argument("--radius", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=780007)
    args = p.parse_args()
    data = generate_input(60, 1024, 0, args.seed,
                          "lapack_dense_geometric_spectrum")
    captured = []
    original_leaf = sub.owned_eigh_n352
    def capture(x):
        captured.append(x.clone()); return original_leaf(x)
    sub.owned_eigh_n352 = capture
    sub.custom_kernel(data.clone())
    sub.owned_eigh_n352 = original_leaf
    leaf = captured[0]

    original_split = sub._n352_low_only_split
    sub._n352_low_only_split = lambda x, stats: split_fp32(
        x, stats, sign_steps=args.steps, power=args.power,
        radius_scale=args.radius,
    )
    def solve_leaf(): return sub._small_n352_eigh(leaf)
    output = solve_leaf()
    print("leaf_check", check_implementation(leaf, output))
    lt = timings(solve_leaf)
    print("leaf_ms", lt, statistics.median(lt))
    sub.owned_eigh_n352 = lambda x: sub._small_n352_eigh(x)
    def solve_full(): return sub._lowrank_geometric352_eigh(data)
    full = solve_full()
    print("full_check", check_implementation(data, full))
    ft = timings(solve_full)
    print("full_ms", ft, statistics.median(ft))
    sub._n352_low_only_split = original_split


if __name__ == "__main__":
    main()
