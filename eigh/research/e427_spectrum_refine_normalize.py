"""Replace either extra CQR in the robust range refinement by normalization."""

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
    "def candidate(data: torch.Tensor, *, low_cqr: bool = True, "
    "high_cqr: bool = True) -> output_t:",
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
        low = operator @ low
        if low_cqr:
            low = _e084_cholesky_orthonormalize256(
                low, passes=1, ridge=1.0e-6
            )
        else:
            low = normalize_columns_(low)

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
        high = high_operator @ high
        high -= low @ (low.mT @ high)
        if high_cqr:
            high = _e084_cholesky_orthonormalize256(
                high, passes=1, ridge=1.0e-6
            )
        else:
            high = normalize_columns_(high)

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
    configurations = ((False, False), (True, False), (False, True), (True, True))
    actual = spectrum_group(benchmark_input_seed(770001))
    for configuration in configurations:
        low, high = configuration
        function = lambda: candidate(
            actual, low_cqr=low, high_cqr=high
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
            low, high = configuration
            output = candidate(
                matrix, low_cqr=low, high_cqr=high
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
