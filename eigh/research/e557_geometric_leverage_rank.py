"""Mathematical rank/leverage screen for geometric1024's A^4 range."""

from __future__ import annotations

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def candidate(data: torch.Tensor, rank: int, leverage: bool):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    identity = torch.eye(n, device=data.device).expand(batch, -1, -1)
    torch.set_float32_matmul_precision("high")
    square = data @ data
    if leverage:
        scores = square.diagonal(dim1=-2, dim2=-1).abs()
        indices = scores.topk(rank, dim=1).indices
        basis = square.gather(
            2, indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
    else:
        basis = square[:, :, :rank].contiguous()
    torch.set_float32_matmul_precision("highest")
    basis = sub.cholesky_orthonormalize(
        basis,
        passes=1,
        ridge=3.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
        gram_precision="highest",
    )
    torch.set_float32_matmul_precision("high")
    basis = square @ basis
    torch.set_float32_matmul_precision("highest")

    seed = torch.empty((batch, n, 384), device=data.device)
    seed[:, :, :rank] = basis
    seed[:, :, rank:] = identity[:, :, rank:384]
    full = sub.compact_wy_orthogonalize_1024x384(
        None,
        seed,
        complete=True,
        newton_steps=1,
        newton_precision="highest",
        paired_replay=True,
    )
    basis = full[:, :, :rank]
    complement = full[:, :, rank:]
    projected = basis.mT @ data @ basis
    values, rotation = torch.linalg.eigh(projected)
    dominant = basis @ rotation
    vectors = torch.cat((complement, dominant), dim=2)
    all_values = torch.cat(
        (
            torch.zeros((batch, n - rank), device=data.device),
            values,
        ),
        dim=1,
    )
    gram = vectors.mT @ vectors
    vectors = 0.5 * vectors @ (3.0 * identity - gram)
    all_values, order = all_values.sort(1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    torch.set_float32_matmul_precision(previous)
    return vectors, all_values


@torch.no_grad()
def main():
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    for rank, leverage in (
        (320, False),
        (320, True),
        (336, False),
        (336, True),
        (344, False),
        (344, True),
    ):
        try:
            output = candidate(data, rank, leverage)
            print(
                f"rank={rank} leverage={leverage} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"rank={rank} leverage={leverage} "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )


if __name__ == "__main__":
    main()
