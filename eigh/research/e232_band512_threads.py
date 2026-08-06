"""NCU-directed CTA-size scan for the cluster8 n512 B32 chase."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def timed(function, repeats=9, warmup=2):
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
def reduce(matrix: torch.Tensor, threads: int):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    sub._e214_n512_cluster8_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (threads, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    reference = reduce(band, 512)
    torch.cuda.synchronize()
    for threads in (128, 256, 384, 512, 640, 768, 1024):
        median, samples, output = timed(
            lambda threads=threads: reduce(band, threads)
        )
        tri_delta = float((output[0] - reference[0]).abs().amax())
        reflector_delta = float((output[1] - reference[1]).abs().amax())
        print(
            f"threads={threads:4d} median_ms={median:.6f} "
            f"tri_delta={tri_delta:.3g} reflector_delta={reflector_delta:.3g} "
            f"samples={samples}",
            flush=True,
        )


if __name__ == "__main__":
    main()
