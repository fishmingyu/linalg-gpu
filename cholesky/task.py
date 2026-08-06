"""Cholesky input generator and checker used by the retained local harness.

The numerical contract mirrors ``gpu-mode/reference-kernels`` at commit
``51e22db671d36c1c76091c43c36a44546ba324a1``.  Timing-loop parity with the
unpublished official evaluator is not claimed; see ``REPRODUCING.md``.
"""

from __future__ import annotations

import torch


input_t = torch.Tensor
output_t = torch.Tensor

_RECON_RTOL_FACTOR = 20.0
_TRIANGULAR_RTOL_FACTOR = 8.0


def _symmetrize(a: torch.Tensor) -> torch.Tensor:
    return 0.5 * (a + a.transpose(-1, -2))


def _random_orthogonal(
    batch: int,
    n: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    x = torch.randn(
        (batch, n, n), device=device, dtype=torch.float32, generator=generator
    )
    q, r = torch.linalg.qr(x)
    signs = torch.where(
        torch.diagonal(r, dim1=-2, dim2=-1) >= 0,
        torch.ones((), device=device),
        -torch.ones((), device=device),
    )
    return q * signs.unsqueeze(-2)


def _dense_spd(a: torch.Tensor, damping: float) -> torch.Tensor:
    n = a.shape[-1]
    out = (a @ a.transpose(-1, -2)) / float(max(n, 1))
    out.diagonal(dim1=-2, dim2=-1).add_(damping)
    return _symmetrize(out).contiguous()


def generate_input(
    batch: int,
    n: int,
    cond: int,
    seed: int,
    case: str = "dense",
) -> input_t:
    assert batch > 0
    assert n > 0
    assert cond >= 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    case = case.lower()

    if case == "dense":
        a = torch.randn(
            (batch, n, n),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        return _dense_spd(a, 10.0 ** -max(cond, 2))

    if case == "diagonal":
        diagonal = torch.logspace(
            0.0,
            -float(max(cond, 1)),
            n,
            device=device,
            dtype=torch.float32,
        )
        return torch.diag_embed(diagonal.expand(batch, n)).contiguous()

    if case == "spectrum":
        values = torch.logspace(
            0.0,
            -float(max(cond, 1)),
            n,
            device=device,
            dtype=torch.float32,
        ).expand(batch, n)
        q = _random_orthogonal(batch, n, generator, device)
        return _symmetrize(
            (q * values.unsqueeze(-2)) @ q.transpose(-1, -2)
        ).contiguous()

    if case == "lowrank":
        rank = max(1, min(n // 8, 64))
        factors = torch.randn(
            (batch, n, rank),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        out = (factors @ factors.transpose(-1, -2)) / float(rank)
        out.diagonal(dim1=-2, dim2=-1).add_(10.0 ** -max(cond, 3))
        return _symmetrize(out).contiguous()

    if case == "rowscale":
        a = torch.randn(
            (batch, n, n),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        base = _dense_spd(a, 1.0e-3)
        scales = torch.logspace(
            0.0,
            -0.5 * float(max(cond, 2)),
            n,
            device=device,
            dtype=torch.float32,
        )
        out = scales.reshape(1, n, 1) * base * scales.reshape(1, 1, n)
        out.diagonal(dim1=-2, dim2=-1).add_(1.0e-6)
        return _symmetrize(out).contiguous()

    if case == "tridiagonal":
        diagonal = torch.empty(
            (batch, n), device=device, dtype=torch.float32
        ).uniform_(1.5, 2.5, generator=generator)
        off_diagonal = torch.empty(
            (batch, max(n - 1, 0)), device=device, dtype=torch.float32
        ).uniform_(-0.25, 0.25, generator=generator)
        out = torch.diag_embed(diagonal)
        if n > 1:
            out = (
                out
                + torch.diag_embed(off_diagonal, offset=1)
                + torch.diag_embed(off_diagonal, offset=-1)
            )
        return out.contiguous()

    raise ValueError(f"unknown Cholesky test case: {case}")


def ref_kernel(data: input_t) -> output_t:
    return torch.linalg.cholesky_ex(data, check_errors=False).L


def _matrix_l1_norm(value: torch.Tensor) -> torch.Tensor:
    return torch.linalg.matrix_norm(value, ord=1, dim=(-2, -1))


@torch.no_grad()
def check_implementation(data: input_t, output: output_t) -> tuple[bool, str]:
    if not isinstance(output, torch.Tensor):
        return False, "output must be a torch.Tensor"
    if output.shape != data.shape:
        return False, f"output shape must be {tuple(data.shape)}, got {tuple(output.shape)}"
    if output.dtype != torch.float32:
        return False, f"output dtype must be torch.float32, got {output.dtype}"
    if output.device != data.device:
        return False, f"output must be on {data.device}, got {output.device}"
    if not torch.isfinite(output).all().item():
        return False, "output contains NaN or Inf"

    batch, n, _ = data.shape
    eps = torch.finfo(torch.float32).eps
    scale = _matrix_l1_norm(data).clamp_min(torch.finfo(torch.float32).tiny)
    upper_residual = _matrix_l1_norm(torch.triu(output, diagonal=1))
    if torch.any(
        upper_residual > _TRIANGULAR_RTOL_FACTOR * max(n, 1) * eps * scale
    ).item():
        worst = (upper_residual / scale).amax().item()
        return (
            False,
            f"output is not lower triangular enough: relative_residual={worst:.3g}",
        )

    if torch.any(torch.diagonal(output, dim1=-2, dim2=-1) <= 0).item():
        return False, "output diagonal must be strictly positive"

    old_tf32 = torch.backends.cuda.matmul.allow_tf32 if data.is_cuda else False
    try:
        if data.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        reconstruction = output @ output.transpose(-1, -2)
    finally:
        if data.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32

    residual = _matrix_l1_norm(reconstruction - data)
    if torch.any(
        residual > _RECON_RTOL_FACTOR * max(n, 1) * eps * scale
    ).item():
        worst = (residual / scale).amax().item()
        return False, f"L @ L.T does not reconstruct A: relative_residual={worst:.3g}"
    scaled = (residual / (eps * max(n, 1) * scale)).amax().item()
    return True, f"scaled_reconstruction_residual={scaled:.3g}; batch={batch}; n={n}"
