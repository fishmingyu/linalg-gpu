"""E1371: Triton TF32x3 GEMM economics for dense2048 root recurrence."""

from __future__ import annotations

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
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1369_dense2048_low1_exact_gram_invsqrt as prior
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1371_b8_n1024_tf32x3_gemm_sweep.json"


@triton.jit
def _gemm_x3(
    left, right, output, n: tl.constexpr,
    block: tl.constexpr, kblock: tl.constexpr,
    pipeline_stages: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    acc = tl.zeros((block, block), dtype=tl.float32)
    for start in tl.range(0, n, kblock, num_stages=pipeline_stages):
        inner = start + tl.arange(0, kblock)
        a = tl.load(
            left + batch * n * n + rows[:, None] * n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n), other=0.0,
        )
        b = tl.load(
            right + batch * n * n + inner[:, None] * n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n), other=0.0,
        )
        acc += tl.dot(a, b, input_precision="tf32x3")
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :], acc,
        mask=(rows[:, None] < n) & (cols[None, :] < n),
    )


def gemm(left, right, config):
    block, kblock, warps, stages = config
    output = torch.empty_like(left)
    tiles = triton.cdiv(left.shape[-1], block)
    _gemm_x3[(left.shape[0], tiles, tiles)](
        left, right, output, n=left.shape[-1], block=block, kblock=kblock,
        pipeline_stages=stages, num_warps=warps, num_stages=stages,
    )
    return output


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def timing(function, repeats=12):
    function(); torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    _, (checkpoint, _) = prior.capture(data)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    gram = checkpoint.mT @ checkpoint
    scale = prior.ALPHA_SCALE * gram.diagonal(dim1=-2, dim2=-1).mean(
        dim=-1, keepdim=True
    )
    left = gram / scale[:, :, None]
    right = torch.eye(1024, device=gram.device).expand(8, -1, -1).clone()
    torch.set_float32_matmul_precision("highest")
    reference = left @ right
    highest_timing = timing(lambda: left @ right)
    torch.set_float32_matmul_precision("high")
    high_timing = timing(lambda: left @ right)
    torch.set_float32_matmul_precision(previous)

    configs = [
        (block, kblock, warps, stages)
        for block in (64, 128)
        for kblock in (32, 64)
        for warps in (4, 8)
        for stages in (1, 2, 3)
    ]
    rows = []
    for config in configs:
        try:
            output = gemm(left, right, config)
            difference = (output - reference).abs()
            row = {
                "config": list(config),
                "max_abs_vs_highest": float(difference.amax()),
                "mean_abs_vs_highest": float(difference.mean()),
                "timing": timing(lambda c=config: gemm(left, right, c)),
                "error": None,
            }
        except Exception as exception:
            torch.cuda.synchronize()
            row = {
                "config": list(config), "timing": None,
                "error": repr(exception),
            }
        rows.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in rows if row["timing"]]
    best = min(valid, key=lambda row: row["timing"]["median_ms"]) if valid else None
    result = {
        "experiment": "E1371 b8 n1024 TF32x3 GEMM sweep",
        "submission_sha256": digest,
        "high_timing": high_timing,
        "highest_timing": highest_timing,
        "rows": rows,
        "best": best,
        "decision": (
            "CONTINUE_RECURRENCE" if best
            and best["timing"]["median_ms"] <= 1.8 * high_timing["median_ms"]
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
