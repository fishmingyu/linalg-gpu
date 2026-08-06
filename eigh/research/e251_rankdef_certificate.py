"""Tune the packed rankdef512 output certificate dimensions."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def certify(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    *,
    probe_count: int,
    half_width: int,
):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        centers = (n // 4, 7 * n // 16, 5 * n // 8, 13 * n // 16)
        indices = torch.cat(
            tuple(
                torch.arange(
                    center - half_width,
                    center + half_width + 1,
                    device=data.device,
                )
                for center in centers
            )
        )
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        probes = sub._rademacher_probes(n, probe_count, data.device)
        probe_rhs = probes[None].expand(batch, -1, -1)
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :probe_count]
        compressed_scaled = q_products[:, :, probe_count:]
        packed_rhs = torch.cat((probe_rhs, compressed, selected), dim=2)
        products = data @ packed_rhs
        source_probe = products[:, :, :probe_count]
        compressed_residual = (
            products[:, :, probe_count : 2 * probe_count]
            - compressed_scaled
        )
        residual = (
            products[:, :, 2 * probe_count :]
            - selected * selected_values[:, None, :]
        )
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        eye = torch.eye(selected_count, device=data.device)
        orthogonality_score = (
            selected.mT @ selected - eye
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / value_scale[:, 0]
        probe_score = (
            compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
            / source_probe.square().sum(dim=1).sqrt().amax(dim=1)
            .clamp_min(1.0e-30)
        )
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 200.0 * n * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * n * eps)
            & (probe_score <= 5.0e-3)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
            & torch.isfinite(probe_score)
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@contextmanager
def certificate_policy(probes: int, half_width: int):
    original = sub._e204_certify_rankdef512_output
    try:
        sub._e204_certify_rankdef512_output = (
            lambda data, vectors, values: certify(
                data,
                vectors,
                values,
                probe_count=probes,
                half_width=half_width,
            )
        )
        yield
    finally:
        sub._e204_certify_rankdef512_output = original


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


def rankdef_input(declared_seed: int, cond: int = 0, batch: int = 640):
    return generate_input(
        batch,
        512,
        cond,
        benchmark_input_seed(declared_seed),
        "rankdef",
    )


@torch.no_grad()
def main():
    actual = rankdef_input(770003)
    configs = ((16, 8), (8, 8), (8, 6), (4, 6))
    passing = []
    for probes, half_width in configs:
        with certificate_policy(probes, half_width):
            median, samples, output = timed(lambda: sub.custom_kernel(actual))
        good, message = check_implementation(actual, output)
        print(
            f"probes={probes} half={half_width} median_ms={median:.6f} "
            f"samples={samples} correct={good} {message}",
            flush=True,
        )
        if good:
            passing.append((median, probes, half_width))
    _, probes, half_width = min(passing)
    for cond in (0, 1, 2, 4):
        for declared_seed in (17, 5907, 99173, 20260703, 314159, 675891):
            matrix = rankdef_input(declared_seed, cond=cond, batch=16)
            with certificate_policy(probes, half_width):
                output = sub.custom_kernel(matrix)
            good, message = check_implementation(matrix, output)
            print(
                f"cond={cond} seed={declared_seed} probes={probes} "
                f"half={half_width} correct={good} {message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
