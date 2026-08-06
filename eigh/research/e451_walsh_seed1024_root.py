"""Walsh-mixed range seeds for the heterogeneous n1024 root split."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e449_spectral1024_root_budget import split
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def walsh_finish(
    matrix: torch.Tensor,
    eye: torch.Tensor,
    low_projector: torch.Tensor,
    low: torch.Tensor,
    *,
    range_iterations: int,
    reorthogonalize_every: int,
    orthogonalize_fn,
    power_range_iteration: bool,
    high_iterations: int,
    direct_complement: bool,
    normalize_high: bool,
):
    batch, n, rank = low.shape
    # The legacy helper folds at most nine parity bits because its production
    # callers request fewer than 512 probes.  A complete n1024 Walsh basis
    # also needs the bit-9 fold; construct it explicitly here.
    indices = torch.arange(n, device=matrix.device, dtype=torch.int64)[:, None]
    masks = torch.arange(n, device=matrix.device, dtype=torch.int64)[None, :]
    parity = indices & masks
    parity = torch.bitwise_xor(parity, parity >> 8)
    parity = torch.bitwise_xor(parity, parity >> 4)
    parity = torch.bitwise_xor(parity, parity >> 2)
    parity = torch.bitwise_xor(parity, parity >> 1) & 1
    walsh = torch.where(parity == 0, 1.0, -1.0) / n**0.5
    low = walsh[:, :rank].expand(batch, -1, -1).clone()
    if power_range_iteration:
        operator = low_projector
        power = 1
        while power < reorthogonalize_every:
            operator = operator @ operator
            power *= 2
        for _ in range(range_iterations // reorthogonalize_every):
            low = operator @ low
            low = orthogonalize_fn(
                low,
                passes=2,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
    else:
        for iteration in range(range_iterations):
            low = low_projector @ low
            if (iteration + 1) % reorthogonalize_every == 0:
                low = orthogonalize_fn(
                    low,
                    passes=2,
                    ridge=1.0e-6,
                    final_ridge=1.0e-8,
                    inverse_precision="highest",
                )
            else:
                sub.normalize_columns_(low)

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    if direct_complement:
        high = walsh[:, rank:].expand(batch, -1, -1).clone()
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
        high = torch.baddbmm(
            high, low, low.mT @ high, beta=1.0, alpha=-1.0
        )
    else:
        high_projector = eye - low_projector
        high = walsh[:, rank:].expand(batch, -1, -1).clone()
        torch.set_float32_matmul_precision(previous)
        for _ in range(high_iterations):
            high = high_projector @ high
            if normalize_high:
                sub.normalize_columns_(high)
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous)
    high = orthogonalize_fn(
        high,
        passes=2,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children


@contextmanager
def patched():
    original = sub._asymmetric_split_finish
    sub._asymmetric_split_finish = walsh_finish
    try:
        yield
    finally:
        sub._asymmetric_split_finish = original


def call(matrix, sign, range_iterations, reorth):
    with patched():
        return split(matrix, sign, range_iterations, reorth)


def timed(function, repeats=3):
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
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    profiles = ("spectrum", "psd", "rankdef", "nearrank", "band")
    selected = torch.zeros_like(labels, dtype=torch.bool)
    for profile in profiles:
        selected |= labels == ref._MIXED_PROFILES.index(profile)
    matrix = data[selected].contiguous()
    selected_labels = labels[selected]
    identity = torch.eye(1024, device=matrix.device)[None]

    for sign, range_iterations, reorth in ((6, 6, 3), (8, 8, 4)):
        try:
            function = lambda s=sign, r=range_iterations, c=reorth: call(
                matrix, s, r, c
            )
            median, samples = timed(function)
            basis, children = function()
            low = basis[:, :, :512]
            high = basis[:, :, 512:]
            cross = (low.mT @ (matrix @ high)).abs().sum(1).amax(1)
            scale = matrix.abs().sum(1).amax(1).clamp_min(1.0e-30)
            orth = (basis.mT @ basis - identity).abs().sum(1).amax(1)
            finite = torch.isfinite(basis).all(dim=(1, 2))
            print(
                f"config sign={sign} range={range_iterations} reorth={reorth} "
                f"median={median:.4f} samples={samples}",
                flush=True,
            )
            for index, profile in enumerate(ref._MIXED_PROFILES):
                group = selected_labels == index
                if bool(group.any()):
                    print(
                        f"  {profile:10s} finite={int(finite[group].sum())}/{int(group.sum())} "
                        f"cross_rel={float((cross[group] / scale[group]).amax()):.6g} "
                        f"orth={float(orth[group].amax()):.6g}",
                        flush=True,
                    )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"config sign={sign} range={range_iterations} reorth={reorth} "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )


if __name__ == "__main__":
    main()
