"""Cost model for a whole-batch n1024 dense-to-B32 exact route."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    exact = ~(dense | repeated)
    inputs = (("whole60", data), ("exact35", data[exact].contiguous()))
    for label, matrix in inputs:
        for precision in ("tf32", "tf32x3"):
            median, samples = timed(
                lambda m=matrix, p=precision: sub.dense_to_band32(
                    m, precision=p, save_panels=False
                ),
                repeats=4,
            )
            print(
                f"{label:8s} precision={precision:7s} median={median:.4f} "
                f"samples={samples}"
            )
        _, panels = sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=True
        )
        q = torch.eye(1024, device=matrix.device).expand(
            matrix.shape[0], -1, -1
        ).clone()
        median, samples = timed(
            lambda q=q, panels=panels: sub.dense_panel_backtransform(
                q.clone(), panels, precision="highest"
            ),
            repeats=4,
        )
        print(
            f"{label:8s} dense_backtransform median={median:.4f} "
            f"samples={samples}"
        )


if __name__ == "__main__":
    main()
