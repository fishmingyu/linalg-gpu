"""E904: locate the numerical/performance frontier for n512 H64 replay."""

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
from research import e903_n512_fp16_sparse_wy as base
from utils import clear_l2_cache


EXPECTED_HASH = "e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659"
ACTIVE_PAIRS = 136


@triton.jit
def _operator_builder(
    reflectors,
    operators,
    half_gram: tl.constexpr,
    half_products: tl.constexpr,
):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 509 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 512)
    )
    vectors = tl.load(
        reflectors
        + batch * 512 * 16 * 64
        + (column[None, :] * 16 + spatial_block) * 64
        + reflector_lane,
        mask=reflector_mask,
        other=0.0,
    )
    if half_gram:
        vectors16 = vectors.to(tl.float16)
        gram = tl.dot(
            tl.trans(vectors16), vectors16, out_dtype=tl.float32
        )
    else:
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
    if half_products == 1:
        v_product = vectors.to(tl.float16)
        t_product = triangular.to(tl.float16)
        weighted = tl.dot(
            v_product, tl.trans(t_product), out_dtype=tl.float32
        )
        product = tl.dot(
            weighted.to(tl.float16),
            tl.trans(v_product),
            out_dtype=tl.float32,
        )
    elif half_products == 0:
        weighted = tl.dot(
            vectors,
            tl.trans(triangular),
            input_precision="tf32x3",
        )
        product = tl.dot(
            weighted,
            tl.trans(vectors),
            input_precision="tf32x3",
        )
    elif half_products == 2:
        weighted = tl.dot(
            vectors,
            tl.trans(triangular),
            input_precision="tf32",
        )
        product = tl.dot(
            weighted,
            tl.trans(vectors),
            input_precision="tf32",
        )
    elif half_products == 3:
        weighted = tl.dot(
            vectors,
            tl.trans(triangular),
            input_precision="tf32",
        )
        product = tl.dot(
            weighted,
            tl.trans(vectors),
            input_precision="tf32x3",
        )
    else:
        weighted = tl.dot(
            vectors,
            tl.trans(triangular),
            input_precision="tf32x3",
        )
        product = tl.dot(
            weighted,
            tl.trans(vectors),
            input_precision="tf32",
        )
    rr = local_row[:, None]
    rc = local_row[None, :]
    operator = tl.where(rr == rc, 1.0, 0.0) - product
    tl.store(
        operators
        + (batch * 136 + packed_id) * 64 * 64
        + rr * 64
        + rc,
        operator,
    )


@triton.jit
def _operator_replay(
    q,
    operators,
    block_cols: tl.constexpr,
    dot_mode: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512
    rr = local_row[:, None]
    rc = local_row[None, :]
    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        first = window_id * (window_id + 1) // 2
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator = tl.load(
                operators
                + (batch * 136 + first + spatial_block) * 64 * 64
                + rr * 64
                + rc
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            address = q + q_base + rows[:, None] * 512 + columns[None, :]
            tile = tl.load(
                address,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            if dot_mode == 0:
                operator16 = operator.to(tl.float16)
                tile16 = tile.to(tl.float16)
                transformed = tl.dot(
                    operator16,
                    tile16,
                    out_dtype=tl.float32,
                )
            elif dot_mode == 1:
                transformed = tl.dot(
                    operator.to(tl.float32),
                    tile,
                    input_precision="tf32",
                )
            elif dot_mode == 2:
                transformed = tl.dot(
                    operator.to(tl.float32),
                    tile,
                    input_precision="tf32x3",
                )
            else:
                # FP16 main product plus one or both first-order residual
                # products.  Mode 3 corrects Q quantization, mode 4 corrects
                # H quantization, and mode 5 keeps both cross terms.
                operator16 = operator.to(tl.float16)
                tile16 = tile.to(tl.float16)
                transformed = tl.dot(
                    operator16, tile16, out_dtype=tl.float32
                )
                if dot_mode == 3 or dot_mode == 5:
                    q_residual = (tile - tile16.to(tl.float32)).to(
                        tl.float16
                    )
                    transformed += tl.dot(
                        operator16, q_residual, out_dtype=tl.float32
                    )
                if dot_mode == 4 or dot_mode == 5:
                    h_residual = (
                        operator.to(tl.float32)
                        - operator16.to(tl.float32)
                    ).to(tl.float16)
                    transformed += tl.dot(
                        h_residual, tile16, out_dtype=tl.float32
                    )
            tl.store(
                address,
                transformed,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def candidate(
    vectors,
    reflectors,
    *,
    half_gram,
    half_products,
    store_half,
    dot_mode,
    polar_steps=0,
    polar_precision="high",
):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, ACTIVE_PAIRS, 64, 64),
        device=vectors.device,
        dtype=torch.float16 if store_half else torch.float32,
    )
    _operator_builder[(batch, ACTIVE_PAIRS)](
        reflectors,
        operators,
        half_gram=half_gram,
        half_products=half_products,
        num_warps=2,
        num_stages=1,
    )
    output = vectors.clone()
    _operator_replay[(batch, 8)](
        output,
        operators,
        block_cols=64,
        dot_mode=dot_mode,
        num_warps=4,
        num_stages=1,
    )
    if polar_steps:
        output = base.polar_repair(
            output, steps=polar_steps, precision=polar_precision
        )
    return output


CONFIGS = {
    # Name: half Gram, half final products, half store, replay mode, polar.
    "ieee_x3_f32_x3": (False, False, False, 2, 0),
    "ieee_x3_f32_x1": (False, False, False, 1, 0),
    "ieee_x3_f16_x3": (False, False, True, 2, 0),
    "ieee_half_f16_x3": (False, True, True, 2, 0),
    "half_half_f16_x3": (True, True, True, 2, 0),
    "ieee_x3_f32_half_p1": (False, False, False, 0, 1),
    "ieee_x3_f16_half_p1": (False, False, True, 0, 1),
    "ieee_x3_f32_half_qcorr_p1": (False, False, False, 3, 1),
    "ieee_x3_f32_half_hcorr_p1": (False, False, False, 4, 1),
    "ieee_x3_f32_half_bothcorr_p1": (False, False, False, 5, 1),
    "ieee_x1_f32_half_bothcorr_p0": (False, 2, False, 5, 0),
    "ieee_x1x3_f32_half_bothcorr_p0": (False, 3, False, 5, 0),
    "ieee_x3x1_f32_half_bothcorr_p0": (False, 4, False, 5, 0),
}


def replay_for(config):
    half_gram, half_products, store_half, dot_mode, polar_steps = config
    return lambda q, r: candidate(
        q,
        r,
        half_gram=half_gram,
        half_products=half_products,
        store_half=store_half,
        dot_mode=dot_mode,
        polar_steps=polar_steps,
    )


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timed(function, repeats=8):
    output = function()
    del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@contextmanager
def patches(replay, score_log, call_log):
    original_replay = sub._e243_band32_sparse_wy_replay
    original_owned = sub._mixed512_owned_exact_packed

    def counted(q, r):
        call_log.append(int(q.shape[0]))
        return replay(q, r)

    def owned(dense, band, repair):
        result = original_owned(dense, band, repair)
        if band.shape[0]:
            q, values = result[1]
            residual = (band @ q - q * values[:, None, :]).abs().sum(1).amax(1)
            scale = band.abs().sum(1).amax(1).clamp_min(1.0e-30)
            score_log.append(
                residual
                / (torch.finfo(torch.float32).eps * 512 * scale)
            )
        return result

    sub._e243_band32_sparse_wy_replay = counted
    sub._mixed512_owned_exact_packed = owned
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original_replay
        sub._mixed512_owned_exact_packed = original_owned


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    (vectors, reflectors), capture_checker = base.capture_live_wave(data)
    functions = {"production": base.ORIGINAL_REPLAY}
    functions.update({name: replay_for(config) for name, config in CONFIGS.items()})
    stage = {}
    quality = {}
    reference = functions["production"](vectors, reflectors)
    for name, function in functions.items():
        output = function(vectors, reflectors)
        torch.cuda.synchronize()
        quality[name] = {
            "max_abs_difference": float((output - reference).abs().max()),
            "orthogonality": base.ortho_score(output),
        }
        stage[name] = timed(lambda function=function: function(vectors, reflectors))
        del output

    parents = {}
    for name, function in functions.items():
        score_log, call_log = [], []
        with patches(function, score_log, call_log):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        score = score_log[0]
        parents[name] = {
            "first_band_score_min": float(score.min()),
            "first_band_score_median": float(score.median()),
            "first_band_score_max": float(score.max()),
            "first_band_risk_count": int((score > 100.0).sum()),
            "replay_call_batches": call_log,
            "checker": list(check_implementation(data, output)),
        }
        del output
    result = {
        "experiment": "E904 n512 H64 precision frontier",
        "submission_sha256": digest,
        "capture_checker": list(capture_checker),
        "stage": stage,
        "quality": quality,
        "parents": parents,
    }
    path = ROOT / "results/e904_n512_h64_precision_frontier_e66a5360.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
