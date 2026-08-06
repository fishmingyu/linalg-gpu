"""E1119: one-grid block-diagonal recursive eigenvector backtransform."""

import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1119_blockdiag_backtransform.json"


@triton.jit
def _blockdiag_backtransform_kernel(
    basis,
    children,
    output,
    N: tl.constexpr,
    H: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * BM + tl.arange(0, BM)
    columns = tile_n * BN + tl.arange(0, BN)
    side = tile_n // (H // BN)
    local_columns = columns - side * H
    accumulator = tl.zeros((BM, BN), tl.float32)
    for start in tl.range(0, H, BK, num_stages=3):
        inner = start + tl.arange(0, BK)
        left = tl.load(
            basis
            + batch * N * N
            + rows[:, None] * N
            + (side * H + inner[None, :]),
            mask=(rows[:, None] < N) & (inner[None, :] < H),
            other=0.0,
        )
        right = tl.load(
            children
            + (batch + side * tl.num_programs(0)) * H * H
            + inner[:, None] * H
            + local_columns[None, :],
            mask=(inner[:, None] < H) & (local_columns[None, :] < H),
            other=0.0,
        )
        accumulator += tl.dot(left, right, input_precision="tf32")
    tl.store(
        output + batch * N * N + rows[:, None] * N + columns[None, :],
        accumulator,
        mask=(rows[:, None] < N) & (columns[None, :] < N),
    )


@torch.no_grad()
def candidate(basis, children, bm, bn, warps, stages):
    batch, n, _ = basis.shape
    h = n // 2
    output = torch.empty_like(basis)
    _blockdiag_backtransform_kernel[
        (batch, triton.cdiv(n, bm), triton.cdiv(n, bn))
    ](
        basis,
        children,
        output,
        N=n,
        H=h,
        BM=bm,
        BN=bn,
        BK=32,
        num_warps=warps,
        num_stages=stages,
    )
    return output


@torch.no_grad()
def direct(basis, children):
    batch, n, _ = basis.shape
    h = n // 2
    output = torch.empty_like(basis)
    torch.bmm(basis[:, :, :h], children[:batch], out=output[:, :, :h])
    torch.bmm(basis[:, :, h:], children[batch:], out=output[:, :, h:])
    return output


@torch.no_grad()
def full(basis, children):
    batch, n, _ = basis.shape
    h = n // 2
    block = torch.zeros_like(basis)
    block[:, :h, :h] = children[:batch]
    block[:, h:, h:] = children[batch:]
    return basis @ block


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def screen(batch, n):
    torch.manual_seed(batch + n)
    basis = torch.randn((batch, n, n), device="cuda") / n**0.5
    children = torch.randn((2 * batch, n // 2, n // 2), device="cuda") / n**0.5
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    reference = full(basis, children)
    direct_output = direct(basis, children)
    configs = ((64, 64, 4, 3), (128, 64, 8, 3), (64, 128, 8, 3))
    rows = {}
    for config in configs:
        bm, bn, warps, stages = config
        output = candidate(basis, children, *config)
        error = (reference - output).abs()
        direct_error = (reference - direct_output).abs()
        for _ in range(3):
            full(basis, children)
            direct(basis, children)
            candidate(basis, children, *config)
        samples = {"full": [], "direct": [], "candidate": []}
        for index in range(18):
            order = ("full", "direct", "candidate")
            if index % 2:
                order = tuple(reversed(order))
            for label in order:
                fn = (
                    (lambda: full(basis, children))
                    if label == "full"
                    else (lambda: direct(basis, children))
                    if label == "direct"
                    else (lambda c=config: candidate(basis, children, *c))
                )
                samples[label].append(elapsed(fn))
        rows[f"bm{bm}_bn{bn}_w{warps}_s{stages}"] = {
            "candidate_max_abs_vs_full": float(error.amax()),
            "direct_max_abs_vs_full": float(direct_error.amax()),
            "medians_ms": {
                key: statistics.median(values) for key, values in samples.items()
            },
            "samples_ms": samples,
        }
    torch.set_float32_matmul_precision(previous)
    return rows


def main():
    result = {
        "experiment": "E1119 fused block-diagonal backtransform",
        "shapes": {
            "b331_n512": screen(331, 512),
            "b662_n256": screen(662, 256),
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
