"""Choose between FP16 and mixed-precision sign states before projector use."""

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
    "def candidate(data: torch.Tensor, *, probe_count: int = 1, "
    "commutator_weight: float = 1.0) -> output_t:",
    1,
)
_OLD = '''        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        projector = 0.5 * (eye - sign.to(torch.float32))'''
_NEW = '''        for _ in range(17):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )

        # Mixed-precision branch: one accurate Newton step before the FP16
        # iterate reaches its quantization cycle.
        alternate_sign = sign.to(torch.float32)
        torch.set_float32_matmul_precision("highest")
        alternate_square = alternate_sign @ alternate_sign
        alternate_sign = torch.baddbmm(
            alternate_sign,
            alternate_sign,
            alternate_square,
            beta=1.5,
            alpha=-0.5,
        )

        # Original low-latency branch: two additional FP16 Newton steps.
        torch.set_float32_matmul_precision("high")
        for _ in range(2):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
        production_sign = sign.to(torch.float32)

        # An involutory matrix sign obeys S(SZ)=Z and, as a matrix function of
        # A, commutes with A.  These probe residuals select the better state
        # per matrix without a host-visible branch.
        torch.set_float32_matmul_precision("highest")
        probes = _rademacher_probes(n, probe_count, data.device)
        data_probes = data @ probes

        production_probes = production_sign @ probes
        production_involution = (
            production_sign @ production_probes - probes
        ).square().sum(dim=(1, 2))
        production_commutator = (
            data @ production_probes - production_sign @ data_probes
        ).square().sum(dim=(1, 2))

        alternate_probes = alternate_sign @ probes
        alternate_involution = (
            alternate_sign @ alternate_probes - probes
        ).square().sum(dim=(1, 2))
        alternate_commutator = (
            data @ alternate_probes - alternate_sign @ data_probes
        ).square().sum(dim=(1, 2))

        data_probe_energy = data_probes.square().sum(
            dim=(1, 2)
        ).clamp_min(1.0e-30)
        production_score = production_involution + commutator_weight * (
            production_commutator / data_probe_energy
        )
        alternate_score = alternate_involution + commutator_weight * (
            alternate_commutator / data_probe_energy
        )
        use_alternate = alternate_score < production_score
        sign = torch.where(
            use_alternate[:, None, None], alternate_sign, production_sign
        )
        torch.set_float32_matmul_precision("high")
        projector = 0.5 * (eye - sign)'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("spectrum sign loop changed")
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
        (1, 0.0),
        (1, 1.0),
        (1, 16.0),
        (4, 0.0),
        (4, 1.0),
    )
    actual = spectrum_group(benchmark_input_seed(770001))
    for configuration in configurations:
        count, weight = configuration
        function = lambda: candidate(
            actual,
            probe_count=count,
            commutator_weight=weight,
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
            count, weight = configuration
            output = candidate(
                matrix,
                probe_count=count,
                commutator_weight=weight,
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
