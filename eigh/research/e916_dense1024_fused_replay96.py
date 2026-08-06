"""E916: fuse each dense1024 n96 compact-WY replay node into one kernel."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ORIGINAL = sub.compact_wy_orthogonalize_1024x384
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
DOT_PRECISION = "tf32"
BLOCK_COLS = 16
NUM_WARPS = 4


@triton.jit
def replay96_kernel(
    q,
    v,
    triangular,
    q_stride_b: tl.constexpr,
    q_stride_r: tl.constexpr,
    q_stride_c: tl.constexpr,
    v_stride_b: tl.constexpr,
    v_stride_r: tl.constexpr,
    v_stride_c: tl.constexpr,
    t_stride_b: tl.constexpr,
    t_stride_r: tl.constexpr,
    t_stride_c: tl.constexpr,
    OFFSET: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_column = column_tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    column = OFFSET + local_column
    column_mask = local_column < ROWS
    rank = tl.arange(0, 32)
    p0 = tl.zeros((32, BLOCK_COLS), tl.float32)
    p1 = tl.zeros((32, BLOCK_COLS), tl.float32)
    p2 = tl.zeros((32, BLOCK_COLS), tl.float32)

    for begin in tl.range(0, ROWS, 32):
        local_row = begin + tl.arange(0, 32)
        row_mask = local_row < ROWS
        q_tile = tl.load(
            q
            + batch * q_stride_b
            + (OFFSET + local_row[:, None]) * q_stride_r
            + column[None, :] * q_stride_c,
            mask=row_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        v0 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + rank[None, :] * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        v1 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + (32 + rank[None, :]) * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        v2 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + (64 + rank[None, :]) * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        p0 += tl.dot(tl.trans(v0), q_tile, input_precision=DOT_PRECISION)
        p1 += tl.dot(tl.trans(v1), q_tile, input_precision=DOT_PRECISION)
        p2 += tl.dot(tl.trans(v2), q_tile, input_precision=DOT_PRECISION)

    tbase = triangular + batch * t_stride_b
    w0 = tl.zeros((32, BLOCK_COLS), tl.float32)
    w1 = tl.zeros((32, BLOCK_COLS), tl.float32)
    w2 = tl.zeros((32, BLOCK_COLS), tl.float32)
    for source_block in tl.static_range(0, 3):
        source = source_block * 32 + rank
        source_projection = tl.where(
            source_block == 0,
            p0,
            tl.where(source_block == 1, p1, p2),
        )
        t0 = tl.load(
            tbase
            + source[:, None] * t_stride_r
            + rank[None, :] * t_stride_c
        )
        t1 = tl.load(
            tbase
            + source[:, None] * t_stride_r
            + (32 + rank[None, :]) * t_stride_c
        )
        t2 = tl.load(
            tbase
            + source[:, None] * t_stride_r
            + (64 + rank[None, :]) * t_stride_c
        )
        w0 += tl.dot(tl.trans(t0), source_projection, input_precision=DOT_PRECISION)
        w1 += tl.dot(tl.trans(t1), source_projection, input_precision=DOT_PRECISION)
        w2 += tl.dot(tl.trans(t2), source_projection, input_precision=DOT_PRECISION)

    for begin in tl.range(0, ROWS, 32):
        local_row = begin + tl.arange(0, 32)
        row_mask = local_row < ROWS
        v0 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + rank[None, :] * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        v1 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + (32 + rank[None, :]) * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        v2 = tl.load(
            v
            + batch * v_stride_b
            + local_row[:, None] * v_stride_r
            + (64 + rank[None, :]) * v_stride_c,
            mask=row_mask[:, None],
            other=0.0,
        )
        delta = tl.dot(v0, w0, input_precision=DOT_PRECISION)
        delta += tl.dot(v1, w1, input_precision=DOT_PRECISION)
        delta += tl.dot(v2, w2, input_precision=DOT_PRECISION)
        address = (
            q
            + batch * q_stride_b
            + (OFFSET + local_row[:, None]) * q_stride_r
            + column[None, :] * q_stride_c
        )
        current = tl.load(
            address,
            mask=row_mask[:, None] & column_mask[None, :],
            other=0.0,
        )
        tl.store(
            address,
            current - delta,
            mask=row_mask[:, None] & column_mask[None, :],
        )


def fused_replay96(q, v, triangular, offset):
    rows = 1024 - offset
    block_cols = BLOCK_COLS
    replay96_kernel[(q.shape[0], triton.cdiv(rows, block_cols))](
        q,
        v,
        triangular,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        triangular.stride(0),
        triangular.stride(1),
        triangular.stride(2),
        OFFSET=offset,
        ROWS=rows,
        BLOCK_COLS=block_cols,
        DOT_PRECISION=DOT_PRECISION,
        num_warps=NUM_WARPS,
        num_stages=1,
    )


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def compact_wy_orthogonalize_1024x384(", "def e916_compact_wy(", 1
    )
    begin = source.index("    first_replay = True")
    end = source.index("    torch.set_float32_matmul_precision(newton_precision)", begin)
    replacement = '''    first_replay = True
    for offset, reflector, triangular in reversed(nodes):
        if complete and reflector.shape[-1] == 96 and not first_replay:
            fused_replay96(result, reflector, triangular, offset)
        else:
            if complete and offset:
                active = result[:, offset:, offset:]
                projection = (
                    reflector.mT
                    if first_replay
                    else reflector.mT @ active
                )
            else:
                active = result[:, offset:, :]
                projection = reflector.mT @ active
            active -= reflector @ (triangular.mT @ projection)
        first_replay = False

'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["fused_replay96"] = fused_replay96
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e916_compact_wy"]


CANDIDATE = build_candidate()


def candidate_compact(module, matrix, **kwargs):
    if matrix.shape[-1] == 512 and kwargs.get("complete", False):
        return CANDIDATE(module, matrix, **kwargs)
    return ORIGINAL(module, matrix, **kwargs)


@contextmanager
def patched(candidate):
    sub.compact_wy_orthogonalize_1024x384 = candidate_compact if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


def data_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    global DOT_PRECISION
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    results = {}
    for precision in ("tf32", "tf32x3"):
        DOT_PRECISION = precision
        checks = []
        for rotation in (None, *ROTATIONS):
            data = data_for(rotation)
            output = parent(data, True)
            torch.cuda.synchronize()
            checker = check_implementation(data, output)
            checks.append({"rotation": rotation, "checker": list(checker)})
            print(precision, rotation, checker, flush=True)
            if not checker[0]:
                break
        timing = None
        if len(checks) == 7 and all(row["checker"][0] for row in checks):
            data = data_for()
            parent(data, False); parent(data, True); torch.cuda.synchronize()
            samples = {False: [], True: []}; savings = []
            for pair in range(24):
                order = (False, True) if pair % 2 == 0 else (True, False)
                row = {}
                for candidate in order:
                    row[candidate] = elapsed(lambda candidate=candidate: parent(data, candidate))
                    samples[candidate].append(row[candidate])
                savings.append(row[False] - row[True])
            timing = {
                "median_ms": {str(k): statistics.median(v) for k, v in samples.items()},
                "median_paired_saving_ms": statistics.median(savings),
                "wins": sum(value > 0 for value in savings),
                "samples_ms": {str(k): v for k, v in samples.items()},
                "savings_ms": savings,
            }
            print(precision, timing, flush=True)
        results[precision] = {"checks": checks, "timing": timing}
    result = {
        "experiment": "E916 dense1024 fused n96 compact-WY replay",
        "submission_sha256": digest,
        "results": results,
    }
    path = ROOT / "results/e916_dense1024_fused_replay96_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
