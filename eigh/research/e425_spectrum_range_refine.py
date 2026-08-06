"""Strengthen the low/high range extraction after the FP16 sign projector."""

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
    "def candidate(data: torch.Tensor, *, extra_refine: int = 1, "
    "operator_precision: str = 'high', symmetrize: bool = False) -> output_t:",
    1,
)
_SOURCE = _SOURCE.replace(
    '''        projector = 0.5 * (eye - sign.to(torch.float32))
        operator = projector @ projector
        operator = operator @ operator''',
    '''        projector = 0.5 * (eye - sign.to(torch.float32))
        torch.set_float32_matmul_precision(operator_precision)
        operator = projector @ projector
        operator = operator @ operator
        if symmetrize:
            operator = 0.5 * (operator + operator.mT)''',
    1,
)
_SOURCE = _SOURCE.replace(
    '''        low = operator @ low
        low = _e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )

        high_operator = eye - operator''',
    '''        low = operator @ low
        low = _e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        for _ in range(extra_refine):
            low = operator @ low
            low = _e084_cholesky_orthonormalize256(
                low, passes=1, ridge=1.0e-6
            )

        high_operator = eye - operator''',
    1,
)
_SOURCE = _SOURCE.replace(
    '''        high = _e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )

        basis = torch.cat((low, high), dim=-1)''',
    '''        high = _e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        torch.set_float32_matmul_precision(operator_precision)
        for _ in range(extra_refine):
            high = high_operator @ high
            high -= low @ (low.mT @ high)
            high = _e084_cholesky_orthonormalize256(
                high, passes=1, ridge=1.0e-6
            )

        basis = torch.cat((low, high), dim=-1)''',
    1,
)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
candidate = _NAMESPACE["candidate"]


def spectrum_group(seed: int):
    whole = generate_input(640, 512, 2, seed, "mixed")
    return whole[sub.mixed_profile_masks(whole)["spectrum"]].contiguous()


@torch.no_grad()
def timed(function, repeats: int = 7):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


def main() -> None:
    configurations = (
        (1, "high", False),
        (2, "high", False),
        (1, "highest", False),
        (2, "highest", False),
        (1, "highest", True),
    )
    actual = spectrum_group(benchmark_input_seed(770001))
    for configuration in configurations:
        refine, precision, symmetric = configuration
        function = lambda: candidate(
            actual,
            extra_refine=refine,
            operator_precision=precision,
            symmetrize=symmetric,
        )
        median, samples = timed(function)
        output = function()
        print(
            "actual",
            configuration,
            median,
            samples,
            check_implementation(actual, output),
            flush=True,
        )

    bad_seeds = (2, 17, 123, 99173, 15485863)
    failures = {configuration: 0 for configuration in configurations}
    for global_seed in bad_seeds:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        for configuration in configurations:
            refine, precision, symmetric = configuration
            output = candidate(
                matrix,
                extra_refine=refine,
                operator_precision=precision,
                symmetrize=symmetric,
            )
            good, message = check_implementation(matrix, output)
            failures[configuration] += int(not good)
            print(
                "rotation",
                global_seed,
                configuration,
                good,
                message,
                flush=True,
            )
    print("summary", failures, flush=True)


if __name__ == "__main__":
    main()
