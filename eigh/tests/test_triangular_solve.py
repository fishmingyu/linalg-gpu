import torch

from triton_kernels.triangular_solve import (
    inverse_diagonal_64_,
    triton_solve_lower,
    triton_solve_lower_fused,
)


@torch.no_grad()
def test_triton_lower_solve_matches_residual() -> None:
    torch.manual_seed(41)
    matrix = torch.randn((4, 256, 128), device="cuda", dtype=torch.float32)
    source = torch.randn((4, 128, 128), device="cuda", dtype=torch.float32)
    gram = source @ source.mT + 0.5 * torch.eye(128, device="cuda")
    lower = torch.linalg.cholesky(gram).contiguous()
    actual = triton_solve_lower(matrix, lower)
    residual = lower @ actual.mT - matrix.mT
    relative = residual.norm() / matrix.norm()
    assert relative.item() < 2e-4


@torch.no_grad()
def test_triton_fused_lower_solve_matches_residual() -> None:
    torch.manual_seed(42)
    matrix = torch.randn((4, 256, 128), device="cuda", dtype=torch.float32)
    source = torch.randn((4, 128, 128), device="cuda", dtype=torch.float32)
    gram = source @ source.mT + 0.5 * torch.eye(128, device="cuda")
    lower = torch.linalg.cholesky(gram).contiguous()
    actual = triton_solve_lower_fused(matrix, lower)
    residual = lower @ actual.mT - matrix.mT
    relative = residual.norm() / matrix.norm()
    assert relative.item() < 3e-4


@torch.no_grad()
def test_inverse_diagonal_64_matches_torch() -> None:
    torch.manual_seed(43)
    source = torch.randn((4, 128, 128), device="cuda", dtype=torch.float32)
    lower = torch.linalg.cholesky(
        source @ source.mT + 0.5 * torch.eye(128, device="cuda")
    ).contiguous()
    actual = inverse_diagonal_64_(lower, torch.zeros_like(lower))
    for start in (0, 64):
        block = lower[:, start : start + 64, start : start + 64]
        inverse = actual[:, start : start + 64, start : start + 64]
        identity = torch.eye(64, device="cuda").expand(4, -1, -1)
        torch.testing.assert_close(block @ inverse, identity, rtol=2e-5, atol=2e-5)
