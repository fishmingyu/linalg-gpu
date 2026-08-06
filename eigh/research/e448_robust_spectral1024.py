"""Raw heterogeneous n1024 spectral recursion with stronger median probes.

This intentionally omits the production certificate so a system-eigh repair
cannot hide a failed owned split.
"""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def root_stats(matrix: torch.Tensor, *, steps=32, probes=2):
    return sub.stochastic_lanczos_stats(matrix, steps=32, probes=2)


def child_stats(matrix: torch.Tensor, *, steps=16, probes=2):
    return sub.stochastic_lanczos_stats(matrix, steps=16, probes=2)


@torch.no_grad()
def owned_raw(data: torch.Tensor):
    previous_precision = torch.get_float32_matmul_precision()
    try:
        root_cqr_call = 0
        child_cqr_call = 0

        def root_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal root_cqr_call
            kwargs["gram_precision"] = (
                "highest" if root_cqr_call == 0 else "high"
            )
            root_cqr_call += 1
            return sub._e084_cholesky_orthonormalize512(matrix, **kwargs)

        def child_orthogonalize(matrix: torch.Tensor, **kwargs):
            nonlocal child_cqr_call
            kwargs["gram_precision"] = (
                "highest" if child_cqr_call == 0 else "high"
            )
            child_cqr_call += 1
            return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

        return sub.dense512_manual_eigh(
            data,
            root_sign=6,
            root_range=6,
            root_reorth=3,
            child_sign=8,
            child_range=8,
            child_reorth=8,
            boundary=48,
            root_lanczos=32,
            child_lanczos=16,
            power_range=False,
            child_power_range=False,
            final_newton_steps=1,
            leaf_eigh_fn=sub._dense1024_leaf_eigh,
            root_orthogonalize_fn=root_orthogonalize,
            child_orthogonalize_fn=child_orthogonalize,
            root_lanczos_stats_fn=root_stats,
            child_lanczos_stats_fn=child_stats,
            root_low_precision_sign=False,
            child_low_precision_sign=False,
            root_asymmetric_high_iterations=1,
            root_asymmetric_direct_complement=False,
            root_asymmetric_normalize_high=True,
            child_asymmetric_high_iterations=0,
            child_asymmetric_direct_complement=True,
            child_asymmetric_normalize_high=False,
        )
    finally:
        torch.set_float32_matmul_precision(previous_precision)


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
    union = torch.zeros_like(labels, dtype=torch.bool)
    for profile in profiles:
        mask = labels == ref._MIXED_PROFILES.index(profile)
        union |= mask
        matrix = data[mask].contiguous()
        try:
            median, samples = timed(lambda m=matrix: owned_raw(m))
            output = owned_raw(matrix)
            print(
                f"profile={profile:10s} batch={matrix.shape[0]} "
                f"median={median:.4f} samples={samples} "
                f"check={check_implementation(matrix, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"profile={profile:10s} batch={matrix.shape[0]} "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )
    matrix = data[union].contiguous()
    try:
        median, samples = timed(lambda: owned_raw(matrix), repeats=5)
        output = owned_raw(matrix)
        print(
            f"profile=union      batch={matrix.shape[0]} "
            f"median={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, output)}",
            flush=True,
        )
    except Exception as error:
        torch.cuda.synchronize()
        print(
            f"profile=union batch={matrix.shape[0]} "
            f"ERROR {type(error).__name__}: {error}",
            flush=True,
        )


if __name__ == "__main__":
    main()
