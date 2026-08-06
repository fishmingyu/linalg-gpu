"""E383: pack nearrank certificate columns into two thin GEMMs."""

import importlib.util
from pathlib import Path

import torch


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e383_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


_original = sub._certify_eigh_output


@torch.no_grad()
def _fused(
    data,
    vectors,
    values,
    windows=(),
    *,
    adaptive_gap_count=0,
    eigen_margin=0.975,
    residual_probe_count=0,
    residual_probe_threshold=0.0,
):
    if not residual_probe_count:
        return _original(
            data,
            vectors,
            values,
            windows,
            adaptive_gap_count=adaptive_gap_count,
            eigen_margin=eigen_margin,
            residual_probe_count=0,
            residual_probe_threshold=0.0,
        )
    residual_probe_count = min(residual_probe_count, 8)
    _, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        if adaptive_gap_count:
            gaps = (values[:, 1:] - values[:, :-1]).abs()
            relative_gap = torch.minimum(
                gaps[:, :-1], gaps[:, 1:]
            ) / values[:, 1:-1].abs().clamp_min(1.0e-30)
            positive_start = n // 4
            indices = relative_gap[:, positive_start - 1 :].topk(
                adaptive_gap_count, dim=1, largest=False
            ).indices + positive_start
            if windows:
                fixed_chunks = []
                for numerator, denominator, left, right in windows:
                    center = numerator * n // denominator
                    fixed_chunks.append(
                        torch.arange(
                            max(0, center + left),
                            min(n, center + right),
                            device=data.device,
                        )
                    )
                fixed = torch.cat(fixed_chunks)[None].expand(
                    data.shape[0], -1
                )
                indices = torch.cat((indices, fixed), dim=1)
            selected = vectors.gather(
                2, indices[:, None, :].expand(-1, n, -1)
            )
            selected_values = values.gather(1, indices)
        else:
            chunks = []
            for numerator, denominator, left, right in windows:
                center = numerator * n // denominator
                chunks.append(
                    torch.arange(
                        max(0, center + left),
                        min(n, center + right),
                        device=data.device,
                    )
                )
            indices = torch.cat(chunks)
            selected = vectors.index_select(2, indices)
            selected_values = values.index_select(1, indices)

        probes = sub._rademacher_probes(
            n, residual_probe_count, data.device
        )
        probe_rhs = probes[None].expand(data.shape[0], -1, -1)
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :residual_probe_count]
        compressed_scaled = q_products[:, :, residual_probe_count:]
        packed_rhs = torch.cat((probe_rhs, compressed, selected), dim=2)
        products = data @ packed_rhs
        source_probe = products[:, :, :residual_probe_count]
        compressed_residual = (
            products[
                :,
                :,
                residual_probe_count : 2 * residual_probe_count,
            ]
            - compressed_scaled
        )
        residual = (
            products[:, :, 2 * residual_probe_count :]
            - selected * selected_values[:, None, :]
        )

        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        selected_eye = torch.eye(selected_count, device=data.device)
        orthogonality_score = (
            selected.mT @ selected - selected_eye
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
            (eigen_score <= eigen_margin * 200.0 * float(n) * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * float(n) * eps)
            & (probe_score <= residual_probe_threshold)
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


sub._certify_eigh_output = _fused
custom_kernel = sub.custom_kernel
