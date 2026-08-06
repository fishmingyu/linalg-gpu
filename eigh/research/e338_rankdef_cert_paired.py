"""Paired parent timing for the 4-probe, half-width-6 rankdef certificate."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e251_rankdef_certificate import certificate_policy


@torch.no_grad()
def main():
    matrix = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )

    def baseline():
        return sub.custom_kernel(matrix)

    def candidate(probes, half):
        with certificate_policy(probes, half):
            return sub.custom_kernel(matrix)

    baseline()
    candidate(4, 6)
    torch.cuda.synchronize()
    configs = {
        "baseline": None,
        "p4h6": (4, 6),
        "p2h6": (2, 6),
        "p4h5": (4, 5),
        "p2h5": (2, 5),
    }
    samples = {name: [] for name in configs}
    names = tuple(configs)
    for repeat in range(15):
        shift = repeat % len(names)
        order = names[shift:] + names[:shift]
        if (repeat // len(names)) & 1:
            order = tuple(reversed(order))
        for name in order:
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = baseline() if name == "baseline" else candidate(*configs[name])
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
    medians = {name: statistics.median(value) for name, value in samples.items()}
    output = candidate(2, 5)
    print(f"samples={samples}")
    print(
        f"medians={medians} speedups="
        f"{ {name: medians['baseline']/value for name,value in medians.items() if name != 'baseline'} } "
        f"check={check_implementation(matrix, output)}"
    )


if __name__ == "__main__":
    main()
