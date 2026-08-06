"""Install the spectrum certificate in the complete mixed512 parent."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e415_spectrum_guarded import guarded
from utils import clear_l2_cache


@contextmanager
def patched():
    original = sub._e211_mixed_spectrum512
    sub._e211_mixed_spectrum512 = lambda data: guarded(
        data, solver=original
    )
    try:
        yield
    finally:
        sub._e211_mixed_spectrum512 = original


def custom_kernel(data):
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def main() -> None:
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    functions = {
        "production": lambda: sub.custom_kernel(data),
        "guarded": lambda: custom_kernel(data),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for repeat in range(16):
        order = tuple(functions) if repeat % 2 == 0 else tuple(reversed(functions))
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    for name in functions:
        print(
            name,
            statistics.median(samples[name]),
            min(samples[name]),
            samples[name],
            flush=True,
        )

    for global_seed in (17, 123, 99173, 15485863, 20260703):
        seed = benchmark_input_seed(_combine(770001, global_seed))
        rotated = generate_input(640, 512, 2, seed, "mixed")
        output = custom_kernel(rotated)
        print(
            "rotation",
            global_seed,
            check_implementation(rotated, output),
            flush=True,
        )


if __name__ == "__main__":
    main()
