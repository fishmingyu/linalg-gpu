"""E816: contiguous-factor version of the fused rank512 CQR solve."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e816_packed_fused_trsm512.json"
NAME = "e816_right_trsm512_contiguous_wmma_tf32x1_w4"
ORIGINAL = sub._e084_solve512
SHARED_BYTES = (512 * 32 + 4 * 3 * 256) * 4


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def _pack_lower512_kernel(
    l00,
    l10,
    l11,
    output,
    total,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (512 * 512)
    local = offsets - matrix * 512 * 512
    row = local // 512
    column = local - row * 512
    top = row < 256
    left = column < 256
    block_offset = matrix * 256 * 256
    top_value = tl.load(
        l00 + block_offset + row * 256 + column,
        mask=mask & top & left,
        other=0.0,
    )
    lower_left = tl.load(
        l10 + block_offset + (row - 256) * 256 + column,
        mask=mask & ~top & left,
        other=0.0,
    )
    lower_right = tl.load(
        l11 + block_offset + (row - 256) * 256 + column - 256,
        mask=mask & ~top & ~left,
        other=0.0,
    )
    value = tl.where(top, top_value, tl.where(left, lower_left, lower_right))
    tl.store(output + offsets, value, mask=mask)


def fused_source() -> str:
    return (
        sub._E084_TENSOR_TRSM256_SOURCE
        .replace("constexpr int N = 256;", "constexpr int N = 512;")
        .replace("right_trsm256_wmma_tf32x1_w4", NAME)
    )


@functools.cache
def fused_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(fused_source(), NAME), NAME)


@torch.no_grad()
def pack_factor(factors):
    l00, l10, l11 = factors
    output = torch.empty(
        (l00.shape[0], 512, 512), device=l00.device, dtype=l00.dtype
    )
    _pack_lower512_kernel[(triton.cdiv(output.numel(), 4096),)](
        l00, l10, l11, output, output.numel(), BLOCK=4096,
        num_warps=8, num_stages=1,
    )
    return output


@torch.no_grad()
def fused_solve(matrix: torch.Tensor, factors) -> torch.Tensor:
    lower = pack_factor(factors)
    batch, rows, columns = matrix.shape
    output = torch.empty_like(matrix)
    fused_kernel().launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix, lower, output, batch, rows, columns,
            0, 0, rows, columns, 0,
        ),
        shared_mem=SHARED_BYTES,
    )
    return output


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e084_solve512 = fused_solve if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e084_solve512 = ORIGINAL


@torch.no_grad()
def parent(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=20):
    old(); new(); new(); old(); torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old_samples.append(row[False]); new_samples.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "old_median_ms": statistics.median(old_samples),
        "new_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": old_samples,
        "new_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")
    rhs = data[:, :, :512].contiguous()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    factors = sub._e084_factor512(rhs.mT @ rhs, 1.0e-6)
    torch.set_float32_matmul_precision(previous)
    reference = ORIGINAL(rhs, factors)
    candidate = fused_solve(rhs, factors)
    isolated = paired(lambda: ORIGINAL(rhs, factors), lambda: fused_solve(rhs, factors))
    parent_output = parent(data, True)
    parent_timing = paired(lambda: parent(data, False), lambda: parent(data, True))
    result = {
        "experiment": "E816 contiguous-factor fused TRSM512",
        "submission_sha256": EXPECTED_HASH,
        "isolated_max_abs": float((reference - candidate).abs().amax()),
        "isolated": isolated,
        "parent_checker": list(check_implementation(data, parent_output)),
        "parent": parent_timing,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
