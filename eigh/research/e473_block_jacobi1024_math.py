"""Math/economics prototype for round-robin block Jacobi at n1024.

This intentionally uses framework local EVDs and gather/scatter operations.
Its purpose is to measure sweep convergence and establish the maximum kernel
budget before writing the fixed-size local solver and fused block transforms.
"""

from __future__ import annotations

import time

import torch

from reference import check_implementation, generate_input


def round_robin(blocks: int):
    order = list(range(blocks))
    rounds = []
    for _ in range(blocks - 1):
        rounds.append(tuple((order[i], order[-1 - i]) for i in range(blocks // 2)))
        order = [order[0], order[-1], *order[1:-1]]
    return tuple(rounds)


@torch.no_grad()
def apply_columns(matrix, rotations, pairs, block):
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    for pair_index, (left, right) in enumerate(pairs):
        indices = torch.cat(
            (
                torch.arange(left * block, (left + 1) * block, device=matrix.device),
                torch.arange(right * block, (right + 1) * block, device=matrix.device),
            )
        )
        output[:, :, indices] = matrix[:, :, indices] @ rotations[:, pair_index]
    return output


@torch.no_grad()
def apply_rows(matrix, rotations, pairs, block):
    output = torch.empty_like(matrix)
    for pair_index, (left, right) in enumerate(pairs):
        indices = torch.cat(
            (
                torch.arange(left * block, (left + 1) * block, device=matrix.device),
                torch.arange(right * block, (right + 1) * block, device=matrix.device),
            )
        )
        output[:, indices, :] = rotations[:, pair_index].mT @ matrix[:, indices, :]
    return output


@torch.no_grad()
def local_rotations(matrix, pairs, block):
    local = []
    for left, right in pairs:
        indices = torch.cat(
            (
                torch.arange(left * block, (left + 1) * block, device=matrix.device),
                torch.arange(right * block, (right + 1) * block, device=matrix.device),
            )
        )
        local.append(matrix[:, indices][:, :, indices])
    packed = torch.stack(local, dim=1)
    _, rotations = torch.linalg.eigh(
        packed.reshape(-1, 2 * block, 2 * block)
    )
    # A sorted local EVD moves the smallest local eigenvalues into the first
    # block on every encounter.  Those wholesale block swaps violate the
    # "rotation close to identity" condition and make cyclic block Jacobi
    # stagnate.  Assign columns back to the side on which each local
    # eigenvector has the largest aggregate overlap.
    overlap = rotations[:, :block, :].square().sum(dim=1)
    assignment = overlap.argsort(dim=1, descending=True)
    rotations = rotations.gather(
        2, assignment[:, None, :].expand(-1, 2 * block, -1)
    )
    return rotations.reshape(matrix.shape[0], len(pairs), 2 * block, 2 * block)


@torch.no_grad()
def sweep(matrix, vectors, schedule, block):
    for pairs in schedule:
        rotations = local_rotations(matrix, pairs, block)
        matrix = apply_columns(matrix, rotations, pairs, block)
        matrix = apply_rows(matrix, rotations, pairs, block)
        matrix = 0.5 * (matrix + matrix.mT)
        vectors = apply_columns(vectors, rotations, pairs, block)
    return matrix, vectors


def off_ratio(matrix):
    diagonal = torch.diag_embed(matrix.diagonal(dim1=-2, dim2=-1))
    return ((matrix - diagonal).square().sum() / matrix.square().sum()).sqrt().item()


@torch.no_grad()
def main():
    # A heterogeneous batch is a stronger convergence diagnostic than only
    # the benign dense profile.
    data = generate_input(4, 1024, 2, 770044, "mixed")
    for block in (64, 32):
        matrix = data.clone()
        vectors = torch.eye(1024, device=data.device).expand(4, -1, -1).clone()
        schedule = round_robin(1024 // block)
        print(
            f"block={block} rounds={len(schedule)} initial_off={off_ratio(matrix):.8g}",
            flush=True,
        )
        for sweep_index in range(1, 7):
            torch.cuda.synchronize()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            wall = time.perf_counter()
            begin.record()
            matrix, vectors = sweep(matrix, vectors, schedule, block)
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end)
            values, order = matrix.diagonal(dim1=-2, dim2=-1).sort(dim=-1)
            ordered_vectors = vectors.gather(
                2, order[:, None, :].expand(-1, 1024, -1)
            )
            check = check_implementation(data, (ordered_vectors, values))
            print(
                f"block={block} sweep={sweep_index} elapsed={elapsed:.4f} "
                f"wall={time.perf_counter()-wall:.4f} off={off_ratio(matrix):.8g} "
                f"check={check}", flush=True,
            )
            if check[0]:
                break


if __name__ == "__main__":
    main()
