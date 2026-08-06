"""Branch-free adaptive Rayleigh repair for spectrum512 outputs."""

from __future__ import annotations

import inspect
import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e413_spectrum_finish_fuzz import GLOBAL_SEEDS
from utils import clear_l2_cache


_SOURCE = inspect.getsource(sub._e211_mixed_spectrum512)
_SOURCE = _SOURCE.replace(
    "def _e211_mixed_spectrum512(data: torch.Tensor) -> output_t:",
    "def candidate(data: torch.Tensor, *, repair_count: int = 16, "
    "second_newton: bool = True) -> output_t:",
    1,
)
_OLD = '''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        return vectors, values'''
_NEW = '''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        if second_newton:
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram

        aq = data @ vectors
        rayleigh = vectors.mT @ aq
        values = rayleigh.diagonal(dim1=-2, dim2=-1).clone()
        off_diagonal = rayleigh.clone()
        off_diagonal.diagonal(dim1=-2, dim2=-1).zero_()
        indices = off_diagonal.square().sum(dim=-1).topk(
            repair_count, dim=-1
        ).indices
        gather = indices[:, None, :].expand(-1, n, -1)
        selected = vectors.gather(2, gather)
        local_rows = rayleigh.gather(
            1, indices[:, :, None].expand(-1, -1, n)
        )
        local = local_rows.gather(
            2, indices[:, None, :].expand(-1, repair_count, -1)
        )
        local = 0.5 * (local + local.mT)
        local_values, rotation = torch.linalg.eigh(local)
        vectors.scatter_(2, gather, selected @ rotation)
        values.scatter_(1, indices, local_values)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        return vectors, values'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("spectrum output block changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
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
        (8, False),
        (16, False),
        (32, False),
        (8, True),
        (16, True),
        (32, True),
    )
    actual = spectrum_group(benchmark_input_seed(770001))
    for configuration in configurations:
        count, newton = configuration
        function = lambda: candidate(
            actual, repair_count=count, second_newton=newton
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

    failures = {configuration: 0 for configuration in configurations}
    for global_seed in GLOBAL_SEEDS:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        for configuration in configurations:
            count, newton = configuration
            output = candidate(
                matrix, repair_count=count, second_newton=newton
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
