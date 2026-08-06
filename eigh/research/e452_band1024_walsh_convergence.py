"""Band11 root convergence with Walsh seeds and IEEE CQR checkpoints."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e448_robust_spectral1024 import root_stats
from research.e451_walsh_seed1024_root import patched
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def split(matrix, sign, range_iterations, reorth):
    def orthogonalize(value: torch.Tensor, **kwargs):
        kwargs["gram_precision"] = "highest"
        kwargs["inverse_precision"] = "highest"
        return sub.cholesky_orthonormalize(value, **kwargs)

    with patched():
        return sub.spectral_split_fast_cholesky(
            matrix,
            sign_iterations=sign,
            range_iterations=range_iterations,
            reorthogonalize_every=reorth,
            lanczos_steps=32,
            lanczos_probes=2,
            range_cholesky_passes=1,
            final_cholesky_passes=1,
            skip_final_high_checkpoint=True,
            fused_sign_update=True,
            power_range_iteration=False,
            orthogonalize_fn=orthogonalize,
            lanczos_stats_fn=root_stats,
            low_precision_sign=False,
            asymmetric_high_iterations=1,
            asymmetric_direct_complement=False,
            asymmetric_normalize_high=True,
        )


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
    matrix = data[
        labels == ref._MIXED_PROFILES.index("band")
    ].contiguous()
    identity = torch.eye(1024, device=matrix.device)[None]
    scale = matrix.abs().sum(1).amax(1).clamp_min(1.0e-30)
    for sign, range_iterations, reorth in (
        (8, 8, 4),
        (10, 10, 5),
        (12, 12, 4),
        (12, 16, 4),
        (14, 16, 4),
    ):
        try:
            function = lambda s=sign, r=range_iterations, c=reorth: split(
                matrix, s, r, c
            )
            median, samples = timed(function)
            basis, _ = function()
            low, high = basis[:, :, :512], basis[:, :, 512:]
            cross = (low.mT @ (matrix @ high)).abs().sum(1).amax(1)
            orth = (basis.mT @ basis - identity).abs().sum(1).amax(1)
            print(
                f"sign={sign} range={range_iterations} reorth={reorth} "
                f"median={median:.4f} samples={samples} "
                f"finite={int(torch.isfinite(basis).all(dim=(1,2)).sum())}/11 "
                f"cross_rel_max={float((cross/scale).amax()):.6g} "
                f"orth_max={float(orth.amax()):.6g}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"sign={sign} range={range_iterations} reorth={reorth} "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )


if __name__ == "__main__":
    main()
