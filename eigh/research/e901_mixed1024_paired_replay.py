"""E901: fuse adjacent overlapping H64 replay operators in registers.

Two consecutive operators touch [s,s+64) and [s+32,s+96).  This kernel loads
the three 32-row Q blocks once, keeps the first operator's middle result in
registers, and feeds it directly to the second operator.  It preserves FP16
inputs/FP32 accumulation while removing the overlapped global store/reload.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from research import e892_mixed1024_fp16_replay as replay
from utils import clear_l2_cache


EXPECTED_HASH = "e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659"
OUTPUT = ROOT / "results/e901_mixed1024_paired_replay_e66a5360.json"


@triton.jit
def _paired_h64_replay(q, operators, block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    row = tl.arange(0, 32)
    inner = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024

    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        pair_limit = (block_limit + 1) // 2
        for pair in tl.range(0, pair_limit):
            spatial = pair * 2
            union_start = high_column - 30 + spatial * 32
            rows0 = union_start + row
            rows1 = union_start + 32 + row
            mask0 = (rows0 >= 0) & (rows0 < 1024)
            mask1 = (rows1 >= 0) & (rows1 < 1024)
            q0_address = q + q_base + rows0[:, None] * 1024 + columns[None, :]
            q1_address = q + q_base + rows1[:, None] * 1024 + columns[None, :]
            q0 = tl.load(
                q0_address,
                mask=mask0[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float16)
            q1 = tl.load(
                q1_address,
                mask=mask1[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float16)
            operator0 = (
                ((batch * 32 + window_id) * 32 + spatial) * 64 * 64
            )
            a00 = tl.load(
                operators + operator0 + row[:, None] * 64 + inner[None, :]
            )
            a01 = tl.load(
                operators + operator0 + row[:, None] * 64 + 32 + inner[None, :]
            )
            a10 = tl.load(
                operators + operator0 + (32 + row[:, None]) * 64 + inner[None, :]
            )
            a11 = tl.load(
                operators + operator0 + (32 + row[:, None]) * 64 + 32 + inner[None, :]
            )
            first0 = (
                tl.dot(a00, q0, out_dtype=tl.float32)
                + tl.dot(a01, q1, out_dtype=tl.float32)
            )
            first1 = (
                tl.dot(a10, q0, out_dtype=tl.float32)
                + tl.dot(a11, q1, out_dtype=tl.float32)
            )

            has_second = spatial + 1 < block_limit
            if has_second:
                rows2 = union_start + 64 + row
                mask2 = (rows2 >= 0) & (rows2 < 1024)
                q2_address = q + q_base + rows2[:, None] * 1024 + columns[None, :]
                q2 = tl.load(
                    q2_address,
                    mask=mask2[:, None] & column_mask[None, :],
                    other=0.0,
                ).to(tl.float16)
                operator1 = operator0 + 64 * 64
                b00 = tl.load(
                    operators + operator1 + row[:, None] * 64 + inner[None, :]
                )
                b01 = tl.load(
                    operators + operator1 + row[:, None] * 64 + 32 + inner[None, :]
                )
                b10 = tl.load(
                    operators + operator1 + (32 + row[:, None]) * 64 + inner[None, :]
                )
                b11 = tl.load(
                    operators + operator1 + (32 + row[:, None]) * 64 + 32 + inner[None, :]
                )
                middle = first1.to(tl.float16)
                second1 = (
                    tl.dot(b00, middle, out_dtype=tl.float32)
                    + tl.dot(b01, q2, out_dtype=tl.float32)
                )
                second2 = (
                    tl.dot(b10, middle, out_dtype=tl.float32)
                    + tl.dot(b11, q2, out_dtype=tl.float32)
                )
                tl.store(
                    q1_address,
                    second1,
                    mask=mask1[:, None] & column_mask[None, :],
                )
                tl.store(
                    q2_address,
                    second2,
                    mask=mask2[:, None] & column_mask[None, :],
                )
            else:
                tl.store(
                    q1_address,
                    first1,
                    mask=mask1[:, None] & column_mask[None, :],
                )
            tl.store(
                q0_address,
                first0,
                mask=mask0[:, None] & column_mask[None, :],
            )


REPLAY_WARPS = 4


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float16
    )
    sub._e549_build_band32_sparse_wy1024[
        (batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](reflectors, operators, num_warps=2, num_stages=1)
    output = vectors.clone()
    _paired_h64_replay[(batch, 16)](
        output,
        operators,
        block_cols=64,
        num_warps=REPLAY_WARPS,
        num_stages=1,
    )
    return output


@contextmanager
def patched(enabled: bool):
    original = sub._e549_sparse_wy1024_replay
    if enabled: sub._e549_sparse_wy1024_replay = candidate_replay
    try: yield
    finally: sub._e549_sparse_wy1024_replay = original


def parent(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(functions, pairs=16):
    for function in functions.values(): function()
    torch.cuda.synchronize(); samples = {name: [] for name in functions}; savings=[]
    names=tuple(functions)
    for pair in range(pairs):
        order=names if pair%2==0 else tuple(reversed(names)); local={}
        for name in order:
            local[name]=elapsed(functions[name]);samples[name].append(local[name])
        savings.append(local["production"]-local["candidate"])
    return {
        "median_ms": {k:statistics.median(v) for k,v in samples.items()},
        "samples_ms": samples,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x>0 for x in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed=hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()
    if observed!=EXPECTED_HASH: raise RuntimeError(f"source drift: {observed}")
    torch.cuda.set_device(0)
    data=generate_input(60,1024,2,benchmark_input_seed(770002),"mixed")
    vectors,reflectors=replay.prepare_replay(data)
    candidate_replay(vectors,reflectors);torch.cuda.synchronize()
    result={
        "experiment":"E901 adjacent-pair fused H64 replay",
        "submission_sha256":observed,
        "stage":paired({
            "production":lambda:sub._e549_sparse_wy1024_replay(vectors,reflectors),
            "candidate":lambda:candidate_replay(vectors,reflectors),
        }),
    }
    production,candidate=parent(data,False),parent(data,True)
    result["production_checker"]=list(check_implementation(data,production))
    result["candidate_checker"]=list(check_implementation(data,candidate))
    result["finite"]=bool(torch.isfinite(candidate[0]).all() and torch.isfinite(candidate[1]).all())
    result["parent"]=None
    if result["candidate_checker"][0] and result["stage"]["median_paired_saving_ms"]>=0.15:
        result["parent"]=paired({
            "production":lambda:parent(data,False),
            "candidate":lambda:parent(data,True),
        })
    result["decision"]="CONTINUE" if result["parent"] else "CLOSE"
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":main()
