"""CUDA-event phase attribution for the current repeated512 specialist."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def profiled(data: torch.Tensor):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    groups, width, seed_width = 16, n // 16, 40
    records = []

    def begin(label):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        records.append((label, start, stop))
        return stop

    nodes, coefficients = sub._repeated_krylov_constants(data)
    stop = begin("seed_and_workspace")
    seed = sub._mixed_walsh_probes(n, seed_width, data.device).expand(
        batch, -1, -1
    )
    powers = torch.empty(
        (batch, groups, n, seed_width), device=data.device, dtype=data.dtype
    )
    powers[:, 0].copy_(seed)
    stop.record()

    stop = begin("recurrence15")
    torch.bmm(data, powers[:, 0], out=powers[:, 1])
    for index in range(2, groups):
        torch.baddbmm(
            powers[:, index - 2], data, powers[:, index - 1],
            beta=-1.0, alpha=2.0, out=powers[:, index],
        )
    stop.record()

    stop = begin("coefficient_contract")
    spaces = torch.bmm(
        coefficients.mT.expand(batch, -1, -1),
        powers.view(batch, groups, n * seed_width),
    ).view(batch * groups, n, seed_width)
    stop.record()

    stop = begin("gram40_eigh")
    gram_values, gram_vectors = torch.linalg.eigh(spaces.mT @ spaces)
    keep_values = gram_values[:, -width:].clamp_min(1e-12)
    keep_vectors = (
        gram_vectors[:, :, -width:] / keep_values.sqrt()[:, None, :]
    )
    stop.record()

    stop = begin("assemble_groups")
    spaces = spaces @ keep_vectors
    vectors = spaces.reshape(batch, groups, n, width).permute(0, 2, 1, 3)
    vectors = vectors.reshape(batch, n, n)
    stop.record()

    stop = begin("newton_pre")
    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(
        vectors, vectors, gram, beta=1.5, alpha=-0.5
    )
    stop.record()

    values = nodes.repeat_interleave(width).expand(batch, -1).contiguous()
    torch.set_float32_matmul_precision("high")
    stop = begin("projected_full")
    projected = vectors.mT @ (data @ vectors)
    projected = 0.5 * (projected + projected.mT)
    stop.record()

    stop = begin("sylvester")
    group = torch.arange(n, device=data.device) // width
    cross_group = group[:, None] != group[None, :]
    delta = values[:, None, :] - values[:, :, None]
    safe_delta = torch.where(cross_group[None], delta, 1.0)
    rotation = torch.where(
        cross_group[None], projected / safe_delta, 0.0
    )
    rotation = 0.5 * (rotation - rotation.mT)
    vectors = vectors + vectors @ rotation
    stop.record()

    stop = begin("newton_post")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    stop.record()
    torch.set_float32_matmul_precision(previous)
    return (vectors, values), records


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    mask = sub.mixed_profile_masks(data)["repeated"]
    repeated = data[mask].contiguous()
    sub.mixed_repeated_krylov_eigh(repeated)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    output, records = profiled(repeated)
    stop.record()
    stop.synchronize()
    print(f"count={repeated.shape[0]} total_ms={start.elapsed_time(stop):.6f}")
    for label, begin, end in records:
        print(f"{label:24s} {begin.elapsed_time(end):.6f} ms")
    print(check_implementation(repeated, output))


if __name__ == "__main__":
    main()
