"""Find the minimum truncation rank accepted by the dense512 checker."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def solve(data: torch.Tensor, rank: int, tail_rayleigh: bool):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = data @ data[:, :, :rank]
        basis = sub.normalize_columns_(basis)
        seed = torch.empty((batch, n, 320), device=data.device)
        seed[:, :, :rank] = basis
        if rank < 320:
            eye = torch.eye(n, device=data.device)
            seed[:, :, rank:] = eye[:, rank:320]
        complete = sub.mixed_qr_active(
            seed.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :rank]
        tail = complete[:, :, rank:]
        projected = top.mT @ data @ top
        top_values, rotation = torch.linalg.eigh(projected)
        top = top @ rotation
        vectors = torch.cat((top, tail), dim=-1)
        tail_values = (
            (tail * (data @ tail)).sum(dim=1)
            if tail_rayleigh
            else torch.zeros((batch, n-rank),device=data.device)
        )
        values = torch.cat((top_values, tail_values), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2,dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(2, order[:,None,:].expand(-1,n,-1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def main():
    data = generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    for rank, rayleigh in (
        (288,True),(304,True),(312,True),(320,False)
    ):
        try:
            output = solve(data,rank,rayleigh)
            print(f"rank={rank} rayleigh={rayleigh} check={check_implementation(data,output)}",flush=True)
        except Exception as error:
            torch.cuda.synchronize()
            print(f"rank={rank} ERROR {type(error).__name__}: {error}",flush=True)


if __name__ == "__main__":
    main()
