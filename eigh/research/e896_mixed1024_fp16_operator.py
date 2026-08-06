"""E896: build the exact31 sparse-WY replay operator directly in FP16.

E895's replay consumes FP16-quantized 64x64 operators.  This candidate keeps
the reflector Gram and triangular recurrence in FP32, but uses FP16 tensor
inputs for the final V*T^T and (V*T^T)*V^T products and stores an FP16
workspace.  No standalone cast is launched.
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


EXPECTED_HASH = "01e4dbd780cb2665e10dfe6a69b6ee06f9d0dd6b21705f51fc1f79c72408dc85"
OUTPUT = ROOT / "results/e896_mixed1024_fp16_operator_01e4dbd7.json"


@triton.jit
def _fp16_operator_builder(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    gram = tl.dot(
        tl.trans(vectors), vectors, input_precision="ieee"
    )
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, 32):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )

    vectors16 = vectors.to(tl.float16)
    weighted = tl.dot(
        vectors16,
        tl.trans(triangular.to(tl.float16)),
        out_dtype=tl.float32,
    )
    product = tl.dot(
        weighted.to(tl.float16),
        tl.trans(vectors16),
        out_dtype=tl.float32,
    )
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(
        operator_row == operator_col, 1.0, 0.0
    ) - product
    operator_base = (
        (batch * 32 + window_id) * 32 + spatial_block
    ) * 64 * 64
    tl.store(
        operators
        + operator_base
        + operator_row * 64
        + operator_col,
        operator,
    )


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=torch.float16,
    )
    _fp16_operator_builder[(batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    replay._fp16_sparse_wy1024_replay[(batch, 16)](
        output,
        operators,
        block_cols=64,
        num_warps=4,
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
def main() -> None:
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    torch.cuda.set_device(0)
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    vectors, reflectors = replay.prepare_replay(data)
    candidate_replay(vectors, reflectors)
    torch.cuda.synchronize()
    result = {
        "experiment": "E896 mixed1024 FP16 operator builder",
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
        and result["stage"]["median_paired_saving_ms"] >= 0.2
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
