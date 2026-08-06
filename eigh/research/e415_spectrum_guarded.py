"""Guard the fast spectrum512 solver with narrow residual/orthogonality probes."""

from __future__ import annotations

import statistics

import torch

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e413_spectrum_finish_fuzz import GLOBAL_SEEDS
from utils import clear_l2_cache


@torch.no_grad()
def guarded(
    data: torch.Tensor,
    *,
    return_risk: bool = False,
    solver=None,
):
    if solver is None:
        solver = sub._e211_mixed_spectrum512
    vectors, values = solver(data)
    n = data.shape[-1]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        selected = vectors[:, :, n // 2 - 8 : n // 2 + 8]
        selected_values = values[:, n // 2 - 8 : n // 2 + 8]
        residual = data @ selected - selected * selected_values[:, None, :]
        scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / scale

        eye = torch.eye(16, device=data.device)
        selected_orthogonality = (
            selected.mT @ selected - eye
        ).abs().sum(dim=1).amax(dim=1)

        probe = sub._rademacher_probes(n, 1, data.device)
        orthogonality_probe = vectors.mT @ (vectors @ probe) - probe
        probe_score = orthogonality_probe.square().sum(dim=1).sqrt()[:, 0]

        eps = torch.finfo(torch.float32).eps
        risk = (
            (eigen_score > 0.90 * 200.0 * float(n) * eps)
            | (selected_orthogonality > 0.002)
            | (probe_score > 1.0e-5)
            | ~torch.isfinite(eigen_score)
            | ~torch.isfinite(selected_orthogonality)
            | ~torch.isfinite(probe_score)
        )
    finally:
        torch.set_float32_matmul_precision(previous)

    indices = torch.nonzero(risk, as_tuple=False).flatten()
    if indices.numel():
        exact_values, exact_vectors = torch.linalg.eigh(
            data.index_select(0, indices).contiguous()
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[indices] = exact_vectors
        values[indices] = exact_values
    if return_risk:
        return (vectors, values), risk
    return vectors, values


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


def spectrum_group(seed: int):
    whole = generate_input(640, 512, 2, seed, "mixed")
    return whole[sub.mixed_profile_masks(whole)["spectrum"]].contiguous()


def main() -> None:
    actual = spectrum_group(benchmark_input_seed(770001))
    for name, function in (
        ("production", lambda: sub._e211_mixed_spectrum512(actual)),
        ("guarded", lambda: guarded(actual)),
    ):
        median, samples = timed(function)
        output = function()
        print(
            name,
            median,
            samples,
            check_implementation(actual, output),
            flush=True,
        )

    failures = 0
    total_risk = 0
    for global_seed in GLOBAL_SEEDS:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        matrix = spectrum_group(seed)
        output, risk = guarded(matrix, return_risk=True)
        good, message = check_implementation(matrix, output)
        failures += int(not good)
        total_risk += int(risk.sum())
        print(
            "rotation",
            global_seed,
            "batch",
            matrix.shape[0],
            "risk",
            int(risk.sum()),
            "check",
            good,
            message,
            flush=True,
        )
    print("summary", "failures", failures, "total_risk", total_risk)


if __name__ == "__main__":
    main()
