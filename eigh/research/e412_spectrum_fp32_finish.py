"""Mixed-precision finish for the mixed512 alternating-spectrum sign map.

FP16 Newton--Schulz reaches a quantization limit cycle: different fixed step
counts can alternately pass and fail on rotated inputs.  This candidate keeps
the throughput-heavy prefix in FP16, then performs a short FP32 finish before
forming the projector.
"""

from __future__ import annotations

import inspect
import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


_SOURCE = inspect.getsource(sub._e211_mixed_spectrum512)
_SOURCE = _SOURCE.replace(
    "def _e211_mixed_spectrum512(data: torch.Tensor) -> output_t:",
    "def candidate(data: torch.Tensor, *, half_steps: int = 18, "
    "float_steps: int = 2, finish_precision: str = 'highest') -> output_t:",
    1,
)
_OLD = '''        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        projector = 0.5 * (eye - sign.to(torch.float32))'''
_NEW = '''        for _ in range(half_steps):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        sign = sign.to(torch.float32)
        torch.set_float32_matmul_precision(finish_precision)
        for _ in range(float_steps):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        torch.set_float32_matmul_precision("high")
        projector = 0.5 * (eye - sign)'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("spectrum sign loop changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
candidate = _NAMESPACE["candidate"]


@torch.no_grad()
def timed(function, repeats: int = 5) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
        "output": output,
    }


@torch.no_grad()
def spectrum_group(seed: int) -> torch.Tensor:
    data = generate_input(640, 512, 2, seed, "mixed")
    return data[sub.mixed_profile_masks(data)["spectrum"]].contiguous()


@torch.no_grad()
def main() -> None:
    configurations = (
        (17, 1, "highest"),
        (17, 2, "highest"),
        (18, 1, "highest"),
        (18, 2, "highest"),
        (19, 1, "highest"),
        (19, 2, "highest"),
        (18, 1, "high"),
        (18, 2, "high"),
    )
    actual = spectrum_group(benchmark_input_seed(770001))
    baseline = timed(lambda: sub._e211_mixed_spectrum512(actual))
    print(
        "actual production",
        baseline["median_ms"],
        check_implementation(actual, baseline["output"]),
        flush=True,
    )
    for configuration in configurations:
        half, floating, precision = configuration
        row = timed(
            lambda: candidate(
                actual,
                half_steps=half,
                float_steps=floating,
                finish_precision=precision,
            )
        )
        print(
            "actual",
            configuration,
            row["median_ms"],
            check_implementation(actual, row["output"]),
            flush=True,
        )

    for global_seed in (17, 5907, 99173, 20260703, 900001):
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        for configuration in configurations:
            half, floating, precision = configuration
            output = candidate(
                matrix,
                half_steps=half,
                float_steps=floating,
                finish_precision=precision,
            )
            print(
                "rotation",
                global_seed,
                configuration,
                check_implementation(matrix, output),
                flush=True,
            )


if __name__ == "__main__":
    main()
