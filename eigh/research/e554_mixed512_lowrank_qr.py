"""Replace lowrank512 null-projector powers with a direct column-space QR."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def candidate(data: torch.Tensor, pivot: bool):
    batch, n, _ = data.shape
    rank = 384
    if pivot:
        energy = data.square().sum(dim=1)
        indices = energy.topk(rank, dim=1).indices
        seed = data.gather(
            2, indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
    else:
        seed = data[:, :, :rank].contiguous()
    basis = sub.mixed_qr_active(seed, complete=True, module=None)
    positive = basis[:, :, :rank]
    null = basis[:, :, rank:]
    projected = positive.mT @ data @ positive
    rotation, positive_values = sub._e212_mixed_positive384_eigh(projected)
    vectors = torch.cat((null, positive @ rotation), dim=2)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(n, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    values = torch.cat(
        (
            torch.zeros((batch, n - rank), device=data.device),
            positive_values,
        ),
        dim=1,
    )
    return vectors, values


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    labels = mixed_labels(640, 512, seed)
    lowrank = sub.mixed_profile_masks(data)["lowrank"]
    matrix = data[lowrank].contiguous()
    local_labels = labels[lowrank]
    baseline, samples = timed(lambda: sub._e212_mixed_lowrank512(matrix))
    print(f"baseline={baseline:.4f} samples={samples}", flush=True)
    for pivot in (False, True):
        median, samples = timed(lambda p=pivot: candidate(matrix, p))
        output = candidate(matrix, pivot)
        print(
            f"pivot={pivot} median={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, output)}",
            flush=True,
        )
        for index, profile in enumerate(ref._MIXED_PROFILES):
            group = local_labels == index
            if bool(group.any()):
                profile_check = check_implementation(
                    matrix[group].contiguous(),
                    (
                        output[0][group].contiguous(),
                        output[1][group].contiguous(),
                    ),
                )
                print(
                    f"  profile={profile} count={int(group.sum())} "
                    f"check={profile_check}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
