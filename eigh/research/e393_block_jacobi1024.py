"""Research prototype for 8x8 block-Jacobi at n1024.

Each round diagonalizes four disjoint 256x256 principal block pairs and
applies their rotations to A and Q with batched matrix multiplications.
"""

from __future__ import annotations

import argparse
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def schedule(blocks: int):
    order = list(range(blocks))
    rounds = []
    for _ in range(blocks - 1):
        rounds.append(
            (
                tuple(order[: blocks // 2]),
                tuple(reversed(order[blocks // 2 :])),
            )
        )
        order = [order[0], order[-1], *order[1:-1]]
    return rounds


@torch.no_grad()
def local_eigh(matrix: torch.Tensor, owned: bool):
    if owned:
        if matrix.shape[-1] == 256:
            values, vectors = sub._e208_dense1024_leaf_eigh(matrix)
            return values, vectors
        if matrix.shape[-1] == 128:
            vectors, values = sub._e196_lapack_n128_leaf_eigh(matrix)
            return values, vectors
        raise ValueError("owned local EVD supports n128 or n256")
    values, vectors = torch.linalg.eigh(matrix)
    return values, vectors


@torch.no_grad()
def block_jacobi(
    matrix: torch.Tensor,
    *,
    sweeps: int,
    owned: bool,
    origin_preserving: bool = False,
    precision: str = "highest",
    dense_actions: bool = False,
    block: int = 128,
):
    batch, n, _ = matrix.shape
    block_count = n // block
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    work = matrix.clone()
    vectors = torch.eye(n, device=matrix.device).expand(batch, -1, -1).clone()
    for _ in range(sweeps):
        for left_tuple, right_tuple in schedule(block_count):
            left = torch.tensor(left_tuple, device=matrix.device)
            right = torch.tensor(right_tuple, device=matrix.device)
            blocks = work.reshape(
                batch, block_count, block, block_count, block
            ).permute(0, 1, 3, 2, 4)
            app = blocks[:, left, left]
            apq = blocks[:, left, right]
            aqp = blocks[:, right, left]
            aqq = blocks[:, right, right]
            top = torch.cat((app, apq), dim=-1)
            bottom = torch.cat((aqp, aqq), dim=-1)
            local = torch.cat((top, bottom), dim=-2).reshape(
                batch * (block_count // 2), 2 * block, 2 * block
            ).contiguous()
            _, rotation = local_eigh(local, owned)
            rotation = rotation.reshape(
                batch, block_count // 2, 2 * block, 2 * block
            )
            if origin_preserving:
                # A local EVD sorts by eigenvalue.  Using that order directly
                # can exchange almost the entire p/q subspaces and chase a
                # large coupling just behind the round-robin schedule.  Keep
                # the b vectors with the largest energy in the original left
                # block on the left.  This is only a column permutation, so
                # the local diagonalization is unchanged, while successive
                # rotations approach the block identity as Jacobi converges.
                left_energy = rotation[..., :block, :].square().sum(dim=-2)
                origin_order = left_energy.argsort(dim=-1, descending=True)
                rotation = rotation.gather(
                    -1,
                    origin_order[..., None, :].expand(
                        -1, -1, 2 * block, -1
                    ),
                )

            if dense_actions:
                full = torch.zeros_like(work)
                full_blocks = full.reshape(
                    batch, block_count, block, block_count, block
                ).permute(0, 1, 3, 2, 4)
                full_blocks[:, left, left] = rotation[..., :block, :block]
                full_blocks[:, left, right] = rotation[..., :block, block:]
                full_blocks[:, right, left] = rotation[..., block:, :block]
                full_blocks[:, right, right] = rotation[..., block:, block:]
                work = full.mT @ work @ full
                vectors = vectors @ full
            else:
                # Right action on all A block rows.
                pair_columns = torch.cat(
                    (blocks[:, :, left], blocks[:, :, right]), dim=-1
                )
                transformed = torch.matmul(
                    pair_columns, rotation[:, None]
                )
                blocks[:, :, left] = transformed[..., :block]
                blocks[:, :, right] = transformed[..., block:]

                # Left action on all A block columns.
                pair_rows = torch.cat(
                    (blocks[:, left], blocks[:, right]), dim=-2
                )
                transformed = torch.matmul(
                    rotation.mT[:, :, None], pair_rows
                )
                blocks[:, left] = transformed[..., :block, :]
                blocks[:, right] = transformed[..., block:, :]

                # Accumulate Q with the same right action.
                qblocks = vectors.reshape(
                    batch, block_count, block, block_count, block
                ).permute(0, 1, 3, 2, 4)
                q_pair = torch.cat(
                    (qblocks[:, :, left], qblocks[:, :, right]), dim=-1
                )
                q_transformed = torch.matmul(q_pair, rotation[:, None])
                qblocks[:, :, left] = q_transformed[..., :block]
                qblocks[:, :, right] = q_transformed[..., block:]

    values = work.diagonal(dim1=-2, dim2=-1)
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    torch.set_float32_matmul_precision(previous_precision)
    return vectors, values, work


def timed(fn, repeats=3):
    fn()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="spectrum")
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--owned", action="store_true")
    parser.add_argument("--origin-preserving", action="store_true")
    parser.add_argument("--precision", choices=("highest", "high"), default="highest")
    parser.add_argument("--dense-actions", action="store_true")
    parser.add_argument("--block", choices=(64, 128), type=int, default=128)
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    seed = benchmark_input_seed(770002)
    mixed = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    profile_id = ref._MIXED_PROFILES.index(args.profile)
    matrix = mixed[labels == profile_id][: args.limit].contiguous()
    fn = lambda: block_jacobi(
        matrix,
        sweeps=args.sweeps,
        owned=args.owned,
        origin_preserving=args.origin_preserving,
        precision=args.precision,
        dense_actions=args.dense_actions,
        block=args.block,
    )
    median, samples, (q, values, reduced) = timed(fn)
    offdiag = reduced - torch.diag_embed(
        reduced.diagonal(dim1=-2, dim2=-1)
    )
    relative_off = (
        offdiag.square().sum(dim=(-2, -1)).sqrt()
        / matrix.square().sum(dim=(-2, -1)).sqrt().clamp_min(1.0e-30)
    )
    print(
        f"profile={args.profile} batch={matrix.shape[0]} sweeps={args.sweeps} "
        f"owned={args.owned} median_ms={median:.4f} samples={samples} "
        f"off_max={float(relative_off.max()):.4g}",
        flush=True,
    )
    print(f"check={check_implementation(matrix, (q, values))}", flush=True)


if __name__ == "__main__":
    main()
