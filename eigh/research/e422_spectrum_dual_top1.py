"""Repair the riskiest production spectrum row with an alternate sign path."""

from __future__ import annotations

import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e412_spectrum_fp32_finish import candidate as alternate
from research.e413_spectrum_finish_fuzz import GLOBAL_SEEDS
from utils import clear_l2_cache


@torch.no_grad()
def risk_score(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    n = data.shape[-1]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        selected = vectors[:, :, n // 2 - 8 : n // 2 + 8]
        selected_values = values[:, n // 2 - 8 : n // 2 + 8]
        residual = data @ selected - selected * selected_values[:, None, :]
        scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen = residual.abs().sum(dim=1).amax(dim=1) / scale
        eye = torch.eye(16, device=data.device)
        local_orth = (
            selected.mT @ selected - eye
        ).abs().sum(dim=1).amax(dim=1)
        probe = sub._rademacher_probes(n, 1, data.device)
        probe_error = vectors.mT @ (vectors @ probe) - probe
        probe_orth = probe_error.square().sum(dim=1).sqrt()[:, 0]
        eps = torch.finfo(torch.float32).eps
        score = torch.maximum(
            eigen / (0.90 * 200.0 * float(n) * eps),
            torch.maximum(local_orth / 0.002, probe_orth / 1.0e-5),
        )
        return torch.where(
            torch.isfinite(score),
            score,
            torch.full_like(score, float("inf")),
        )
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def dual(data: torch.Tensor):
    vectors, values = sub._e211_mixed_spectrum512(data)
    scores = risk_score(data, vectors, values)
    top = scores.topk(1)
    indices = top.indices
    repair_data = data.index_select(0, indices).contiguous()
    repair_vectors, repair_values = alternate(
        repair_data,
        half_steps=17,
        float_steps=1,
        finish_precision="highest",
    )
    repair_score = risk_score(
        repair_data, repair_vectors, repair_values
    )
    use_repair = repair_score < top.values
    original_vectors = vectors.index_select(0, indices)
    original_values = values.index_select(0, indices)
    chosen_vectors = torch.where(
        use_repair[:, None, None], repair_vectors, original_vectors
    )
    chosen_values = torch.where(
        use_repair[:, None], repair_values, original_values
    )
    vectors.index_copy_(0, indices, chosen_vectors)
    values.index_copy_(0, indices, chosen_values)
    return vectors, values


def spectrum_group(seed: int):
    whole = generate_input(640, 512, 2, seed, "mixed")
    return whole[sub.mixed_profile_masks(whole)["spectrum"]].contiguous()


@torch.no_grad()
def timed(function, repeats: int = 9):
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
    actual = spectrum_group(benchmark_input_seed(770001))
    for name, function in (
        ("production", lambda: sub._e211_mixed_spectrum512(actual)),
        ("dual", lambda: dual(actual)),
    ):
        median, samples = timed(function)
        output = function()
        print(
            "actual",
            name,
            median,
            samples,
            check_implementation(actual, output),
            flush=True,
        )

    failures = 0
    for global_seed in GLOBAL_SEEDS:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        output = dual(matrix)
        good, message = check_implementation(matrix, output)
        failures += int(not good)
        print("rotation", global_seed, good, message, flush=True)
    print("summary", failures, flush=True)


if __name__ == "__main__":
    main()
