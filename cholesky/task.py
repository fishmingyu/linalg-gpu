from __future__ import annotations

import torch


input_t = torch.Tensor
output_t = torch.Tensor


def _scales(n: int, cond: int, device: torch.device) -> torch.Tensor:
    return torch.logspace(
        0.0, -0.5 * float(cond), n, device=device, dtype=torch.float32
    )


@torch.no_grad()
def generate_input(
    batch: int,
    n: int,
    cond: int,
    seed: int,
    case: str = "covariance",
) -> input_t:
    """Local property-test inputs matching the families in the task statement."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    case = case.lower()

    if case in ("covariance", "dense"):
        x = torch.randn(
            (batch, n, n), device=device, dtype=torch.float32, generator=generator
        )
        a = torch.bmm(x, x.mT) / float(n)
        a.diagonal(dim1=-2, dim2=-1).add_(0.5)
    elif case in ("planted", "spectrum"):
        x = torch.randn(
            (batch, n, n), device=device, dtype=torch.float32, generator=generator
        )
        q = torch.linalg.qr(x).Q
        eigenvalues = torch.logspace(
            0.0, -float(max(cond, 1)), n, device=device, dtype=torch.float32
        )
        a = (q * eigenvalues) @ q.mT
        return 0.5 * (a + a.mT)
    elif case == "diagonal":
        diagonal = torch.logspace(
            0.0, -float(max(cond, 1)), n, device=device, dtype=torch.float32
        ).expand(batch, -1)
        return torch.diag_embed(diagonal).contiguous()
    elif case in ("lowrank", "damped_lowrank"):
        rank = min(n, 32)
        u = torch.randn(
            (batch, n, rank),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        a = torch.bmm(u, u.mT) / float(rank)
        damping = 10.0 ** (-float(max(cond, 1)))
        a.diagonal(dim1=-2, dim2=-1).add_(damping)
    elif case in ("rowscale", "scaled"):
        x = torch.randn(
            (batch, n, n), device=device, dtype=torch.float32, generator=generator
        )
        a = torch.bmm(x, x.mT) / float(n)
        a.diagonal(dim1=-2, dim2=-1).add_(0.5)
        scale = _scales(n, max(cond, 1), device)
        return (a * scale[None, :, None] * scale[None, None, :]).contiguous()
    elif case == "tridiagonal":
        off = 0.2 * torch.rand(
            (batch, max(n - 1, 0)),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        diagonal = torch.ones((batch, n), device=device, dtype=torch.float32)
        if n > 1:
            diagonal[:, :-1] += off
            diagonal[:, 1:] += off
        a = torch.diag_embed(diagonal)
        if n > 1:
            a += torch.diag_embed(off, offset=1) + torch.diag_embed(off, offset=-1)
        return a.contiguous()
    else:
        raise ValueError(f"unknown Cholesky test case: {case}")

    scale = _scales(n, cond, device)
    return (a * scale[None, :, None] * scale[None, None, :]).contiguous()


def ref_kernel(data: input_t) -> output_t:
    return torch.linalg.cholesky_ex(data, check_errors=False).L


@torch.no_grad()
def check_implementation(data: input_t, output: output_t) -> tuple[bool, str]:
    if not isinstance(output, torch.Tensor):
        return False, "output must be a torch.Tensor"
    if output.shape != data.shape:
        return False, f"shape mismatch: expected {tuple(data.shape)}, got {tuple(output.shape)}"
    if output.dtype != torch.float32:
        return False, f"output dtype must be float32, got {output.dtype}"
    if output.device != data.device:
        return False, f"output device must be {data.device}, got {output.device}"
    if not bool(torch.isfinite(output).all().item()):
        return False, "output contains NaN or Inf"
    if bool((output.diagonal(dim1=-2, dim2=-1) <= 0).any().item()):
        return False, "output diagonal is not strictly positive"
    if bool((torch.triu(output, diagonal=1) != 0).any().item()):
        return False, "output is not lower triangular"

    n = data.shape[-1]
    data64 = data.double()
    factor64 = output.double()
    residual = torch.linalg.matrix_norm(
        data64 - factor64 @ factor64.mT, ord=1, dim=(-2, -1)
    )
    scale = torch.linalg.matrix_norm(data64, ord=1, dim=(-2, -1)).clamp_min(1e-30)
    tolerance = 20.0 * max(n, 1) * torch.finfo(torch.float32).eps
    relative = residual / scale
    worst = float(relative.max().item())
    if bool((relative > tolerance).any().item()):
        return False, f"reconstruction residual {worst:.3e} exceeds {tolerance:.3e}"
    return True, f"worst relative reconstruction residual: {worst:.3e}"
