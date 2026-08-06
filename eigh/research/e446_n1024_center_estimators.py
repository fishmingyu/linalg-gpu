"""Quality/cost sweep for heterogeneous n1024 spectral median estimates."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def timed(function, repeats=5):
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
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    mask = ~(dense | repeated)
    matrix = data[mask].contiguous()
    labels = labels[mask]
    true_values = torch.linalg.eigvalsh(matrix)
    configurations = (
        (24, 2),
        (24, 4),
        (32, 2),
        (32, 4),
        (48, 2),
        (48, 4),
        (64, 4),
    )

    for steps, probes in configurations:
        if steps == 3 and probes == 1:
            function = lambda: sub._e189_fused_n1024_lanczos3(matrix)
        else:
            function = lambda s=steps, p=probes: sub.stochastic_lanczos_stats(
                matrix, steps=s, probes=p
            )
        median, samples = timed(function)
        center, lower, upper = function()
        inertia = (true_values < center[:, None]).sum(1)
        covered = (lower <= true_values[:, 0]) & (upper >= true_values[:, -1])
        print(
            f"config steps={steps} probes={probes} median_ms={median:.4f} "
            f"samples={samples} covered={int(covered.sum())}/{matrix.shape[0]}",
            flush=True,
        )
        for index, profile in enumerate(ref._MIXED_PROFILES):
            group = labels == index
            if bool(group.any()):
                deviation = (inertia[group] - 512).abs()
                print(
                    f"  {profile:10s} inertia={inertia[group].tolist()} "
                    f"maxdev={int(deviation.max())}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
