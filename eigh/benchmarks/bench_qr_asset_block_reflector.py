from __future__ import annotations

import time

import torch

from benchmarks.bench_qr_asset_orthogonalize import load_qr_asset
from triton_kernels.symmetric_update import matrix_panel_product, symmetric_rank2k_update


@torch.no_grad()
def qr_compact96(module, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch = matrix.shape[0]
    workspace = torch.zeros_like(matrix)
    tau = torch.zeros((batch, 512), device=matrix.device)
    v32 = torch.empty((batch, 96, 416), device=matrix.device).transpose(1, 2)
    v16 = torch.empty(
        (batch, 96, 416), device=matrix.device, dtype=torch.float16
    ).transpose(1, 2)
    panel = module._n512_gau_panel_kernels()[1]
    panel.launch(
        grid=(batch, 1, 1),
        block=(384, 1, 1),
        shared_mem=(416 * 96 + 96) * 4 + 96 * 8,
        args=[matrix[:, 96:, :96], workspace[:, 96:, :96], tau[:, :96], v32, v16],
    )
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = v32.mT @ v32
    inverse = torch.triu(gram, diagonal=1) + torch.diag_embed(
        tau[:, :96].reciprocal()
    )
    triangular = torch.linalg.solve_triangular(
        inverse,
        torch.eye(96, device=matrix.device).expand(batch, -1, -1),
        upper=True,
    )
    torch.set_float32_matmul_precision(previous_precision)
    reflector = torch.zeros((batch, 512, 96), device=matrix.device)
    reflector[:, 96:, :] = v32
    return reflector, triangular


@torch.no_grad()
def qr_compact96_at(
    module, matrix: torch.Tensor, panel_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    active_start = panel_start + 96
    rows = 512 - active_start
    if rows < 96:
        raise ValueError("rank-96 panel needs at least 96 active rows")
    batch = matrix.shape[0]
    packed = torch.zeros_like(matrix)
    packed[:, 96 : 96 + rows, :96] = matrix[
        :, active_start:, panel_start : panel_start + 96
    ]
    workspace = torch.zeros_like(matrix)
    tau = torch.zeros((batch, 512), device=matrix.device)
    v32 = torch.empty((batch, 96, 416), device=matrix.device).transpose(1, 2)
    v16 = torch.empty(
        (batch, 96, 416), device=matrix.device, dtype=torch.float16
    ).transpose(1, 2)
    module._n512_gau_panel_kernels()[1].launch(
        grid=(batch, 1, 1),
        block=(384, 1, 1),
        shared_mem=(416 * 96 + 96) * 4 + 96 * 8,
        args=[packed[:, 96:, :96], workspace[:, 96:, :96], tau[:, :96], v32, v16],
    )
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = v32.mT @ v32
    inverse = torch.triu(gram, diagonal=1) + torch.diag_embed(
        tau[:, :96].reciprocal()
    )
    triangular = torch.linalg.solve_triangular(
        inverse,
        torch.eye(96, device=matrix.device).expand(batch, -1, -1),
        upper=True,
    )
    torch.set_float32_matmul_precision(previous_precision)
    reflector = torch.zeros((batch, 512, 96), device=matrix.device)
    reflector[:, active_start:, :] = v32[:, :rows, :]
    return reflector, triangular


@torch.no_grad()
def qr_basis96(module, matrix: torch.Tensor) -> torch.Tensor:
    reflector, triangular = qr_compact96(module, matrix)
    active_reflector = reflector[:, 96:, :]
    target = torch.eye(416, device=matrix.device)[:, :96].expand(
        matrix.shape[0], -1, -1
    )
    return target - active_reflector @ (
        triangular @ (active_reflector.mT @ target)
    )


@torch.no_grad()
def block_reflector96(module, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    reflector, triangular = qr_compact96(module, matrix)
    product = matrix_panel_product(
        matrix, reflector, precision="tf32x3", start_k=96
    )
    y = product @ triangular
    correction = triangular.mT @ (reflector.mT @ y)
    companion = y - 0.5 * reflector @ correction
    reduced = symmetric_rank2k_update(
        matrix,
        reflector,
        companion,
        precision="tf32x3",
        active_start=96,
    )
    return reduced, reflector


@torch.no_grad()
def dense_to_block_band96(module, matrix: torch.Tensor):
    reduced = matrix
    nodes = []
    for panel_start in (0, 96, 192, 288):
        active_start = panel_start + 96
        reflector, triangular = qr_compact96_at(
            module, reduced, panel_start
        )
        product = matrix_panel_product(
            reduced,
            reflector,
            precision="tf32x3",
            start_k=active_start,
        )
        y = product @ triangular
        correction = triangular.mT @ (reflector.mT @ y)
        companion = y - 0.5 * reflector @ correction
        reduced = symmetric_rank2k_update(
            reduced,
            reflector,
            companion,
            precision="tf32x3",
            active_start=active_start,
        )
        nodes.append((reflector, triangular))
    return reduced, nodes


@torch.no_grad()
def qr_compact32_at(
    module, matrix: torch.Tensor, panel_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    active_start = panel_start + 32
    rows = 512 - active_start
    batch = matrix.shape[0]
    packed = torch.empty_strided(
        (batch, 512, 96), (512 * 512, 512, 1),
        device=matrix.device, dtype=torch.float32,
    )
    packed.zero_()
    packed[:, :rows, :32] = matrix[
        :, active_start:, panel_start : panel_start + 32
    ]
    workspace = torch.empty_strided(
        (batch, 512, 96), (512 * 512, 512, 1),
        device=matrix.device, dtype=torch.float32,
    )
    tau = torch.zeros((batch, 512), device=matrix.device)
    v32 = torch.empty((batch, 96, 512), device=matrix.device).transpose(1, 2)
    v16 = torch.empty(
        (batch, 96, 512), device=matrix.device, dtype=torch.float16
    ).transpose(1, 2)
    module._n512_gau_panel_kernels()[0].launch(
        grid=(batch, 1, 1),
        block=(384, 1, 1),
        shared_mem=(512 * 96 + 96) * 4 + 96 * 8,
        args=[packed, workspace, tau, v32, v16],
    )
    local = v32[:, :rows, :32]
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = local.mT @ local
    inverse = torch.triu(gram, diagonal=1) + torch.diag_embed(
        tau[:, :32].reciprocal()
    )
    triangular = torch.linalg.solve_triangular(
        inverse,
        torch.eye(32, device=matrix.device).expand(batch, -1, -1),
        upper=True,
    )
    torch.set_float32_matmul_precision(previous_precision)
    reflector = torch.zeros((batch, 512, 32), device=matrix.device)
    reflector[:, active_start:, :] = local
    return reflector, triangular


@torch.no_grad()
def dense_to_block_band32(module, matrix: torch.Tensor):
    reduced = matrix
    nodes = []
    for panel_start in range(0, 448, 32):
        active_start = panel_start + 32
        reflector, triangular = qr_compact32_at(
            module, reduced, panel_start
        )
        product = matrix_panel_product(
            reduced,
            reflector,
            precision="tf32x3",
            start_k=active_start,
        )
        y = product @ triangular
        correction = triangular.mT @ (reflector.mT @ y)
        companion = y - 0.5 * reflector @ correction
        reduced = symmetric_rank2k_update(
            reduced,
            reflector,
            companion,
            precision="tf32x3",
            active_start=active_start,
        )
        nodes.append((reflector, triangular))
    return reduced, nodes


def main() -> None:
    module = load_qr_asset()
    for batch in (16, 640):
        source = torch.randn((batch, 512, 512), device="cuda")
        matrix = 0.5 * (source + source.mT)
        block_reflector96(module, matrix)
        torch.cuda.synchronize()
        samples = []
        for _ in range(4):
            start = time.perf_counter()
            reduced, reflector = block_reflector96(module, matrix)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        band_residual = reduced[:, 192:, :96].norm() / matrix.norm()
        print(batch, sum(samples) / len(samples), band_residual.item())

    for batch in (16, 640):
        source = torch.randn((batch, 512, 512), device="cuda")
        matrix = 0.5 * (source + source.mT)
        dense_to_block_band96(module, matrix)
        torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            reduced, _ = dense_to_block_band96(module, matrix)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        index = torch.arange(512, device="cuda")
        block = torch.div(index, 96, rounding_mode="floor")
        mask = (block[:, None] - block[None, :]).abs() > 1
        residual = reduced[:, mask].norm() / matrix.norm()
        symmetry = (reduced - reduced.mT).norm() / reduced.norm()
        print("full", batch, sum(samples) / len(samples), residual.item(), symmetry.item())

    for batch in (16, 640):
        source = torch.randn((batch, 512, 512), device="cuda")
        matrix = 0.5 * (source + source.mT)
        dense_to_block_band32(module, matrix)
        torch.cuda.synchronize()
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            reduced, _ = dense_to_block_band32(module, matrix)
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - start) * 1e3)
        index = torch.arange(512, device="cuda")
        block = torch.div(index, 32, rounding_mode="floor")
        mask = (block[:, None] - block[None, :]).abs() > 1
        residual = reduced[:, mask].norm() / matrix.norm()
        symmetry = (reduced - reduced.mT).norm() / reduced.norm()
        print("full32", batch, sum(samples) / len(samples), residual.item(), symmetry.item())


if __name__ == "__main__":
    main()
