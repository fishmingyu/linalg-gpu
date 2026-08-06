"""Test projector-power range extraction in the complete dense1024 parent."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def call(data, root_power: bool, child_power: bool):
    original = sub.dense512_manual_eigh

    def wrapped(*args, **kwargs):
        kwargs["power_range"] = root_power
        kwargs["child_power_range"] = child_power
        return original(*args, **kwargs)

    sub.dense512_manual_eigh = wrapped
    try:
        return sub.custom_kernel(data)
    finally:
        sub.dense512_manual_eigh = original


def timed(function, repeats=16):
    function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    for name, root, child in (
        ("production", False, False),
        ("root_power", True, False),
        ("child_power", False, True),
        ("both_power", True, True),
    ):
        try:
            median, samples, output = timed(
                lambda r=root, c=child: call(data, r, c)
            )
            print(
                f"{name} median={median:.6f} samples={samples} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"{name} ERROR {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
