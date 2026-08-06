"""E892: cast-free FP16 tensor-core screen for exact31 sparse-WY replay.

The operator and Q tile remain FP32 in memory.  They are converted in
registers immediately before the 64x64 dot, which accumulates to FP32 and
stores FP32 output.  This avoids standalone cast kernels and retains the
production two-polar cleanup.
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
from research import e890_mixed1024_half_chase as route
from utils import clear_l2_cache


EXPECTED_HASH = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
OUTPUT = ROOT / "results/e892_mixed1024_fp16_replay_c2a2cdf3.json"
EXPERIMENT = "E892 mixed1024 cast-free FP16 sparse-WY replay"
REPLAY_WARPS = 2


@triton.jit
def _fp16_sparse_wy1024_replay(q, operators, block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]

    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator_base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 64 * 64
            operator = tl.load(
                operators
                + operator_base
                + operator_row * 64
                + operator_col
            ).to(tl.float16)
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            address = q + q_base + rows[:, None] * 1024 + columns[None, :]
            tile = tl.load(
                address,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            ).to(tl.float16)
            tile = tl.dot(operator, tile, out_dtype=tl.float32)
            tl.store(
                address,
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=torch.float32,
    )
    sub._e549_build_band32_sparse_wy1024[
        (batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](reflectors, operators, num_warps=2, num_stages=1)
    output = vectors.clone()
    _fp16_sparse_wy1024_replay[(batch, 16)](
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
    if enabled:
        sub._e549_sparse_wy1024_replay = candidate_replay
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = original


def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs: int) -> dict:
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def prepare_replay(data: torch.Tensor):
    _, _, _, _, exact = route.route_masks(data)
    exact_data = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_data)
    dense = exact_data[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
        cluster_gram=True,
    )
    band = torch.cat((reduced, exact_data[native].contiguous()), dim=0)
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, _ = sub._e549_tridiag_solve1024(tridiagonal)
    return vectors, reflectors


@torch.no_grad()
def main() -> None:
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    torch.cuda.set_device(0)
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    vectors, reflectors = prepare_replay(data)
    candidate_replay(vectors, reflectors)
    torch.cuda.synchronize()
    result = {
        "experiment": EXPERIMENT,
        "submission_sha256": observed,
        "stage": paired(
            {
                "production": lambda: sub._e549_sparse_wy1024_replay(
                    vectors, reflectors
                ),
                "candidate": lambda: candidate_replay(vectors, reflectors),
            },
            16,
        ),
    }
    production = parent(data, False)
    candidate = parent(data, True)
    result["production_checker"] = list(check_implementation(data, production))
    result["candidate_checker"] = list(check_implementation(data, candidate))
    result["finite"] = bool(
        torch.isfinite(candidate[0]).all() and torch.isfinite(candidate[1]).all()
    )
    result["parent"] = None
    if (
        result["candidate_checker"][0]
        and result["stage"]["median_paired_saving_ms"] >= 0.5
    ):
        result["parent"] = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            16,
        )
    result["decision"] = "CONTINUE" if result["parent"] else "CLOSE"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
