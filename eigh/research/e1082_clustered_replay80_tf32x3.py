"""E1082: tensorize clustered active-QR's identity replay with TF32x3."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1082b_clustered_replay80_tf32x3_large.json"
ORIGINAL = sub._clustered_qr_active176_compact


@triton.jit
def _left80_x3(
    triangular, panel, output,
    batch_stride_t: tl.constexpr, row_stride_t: tl.constexpr,
    batch_stride_p: tl.constexpr, row_stride_p: tl.constexpr,
    col_stride_p: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    tiles_n: tl.constexpr = tl.cdiv(416, BN)
    tile_m = tile // tiles_n
    tile_n = tile - tile_m * tiles_n
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in tl.range(0, 80, BK, num_stages=3):
        inner = start + tl.arange(0, BK)
        # T.T @ V.T.  The panel is physically column-major after transpose.
        a = tl.load(
            triangular + batch * batch_stride_t
            + inner[:, None] * row_stride_t + rows[None, :],
            mask=(inner[:, None] < 80) & (rows[None, :] < 80), other=0.0,
        )
        b = tl.load(
            panel + batch * batch_stride_p
            + cols[None, :] * row_stride_p + inner[:, None] * col_stride_p,
            mask=(inner[:, None] < 80) & (cols[None, :] < 416), other=0.0,
        )
        acc += tl.dot(tl.trans(a), b, input_precision="tf32x3")
    tl.store(
        output + batch * 80 * 416 + rows[:, None] * 416 + cols[None, :],
        acc,
        mask=(rows[:, None] < 80) & (cols[None, :] < 416),
    )


@triton.jit
def _update80_x3(
    active, panel, transformed,
    batch_stride_a: tl.constexpr, row_stride_a: tl.constexpr,
    batch_stride_p: tl.constexpr, row_stride_p: tl.constexpr,
    col_stride_p: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    tiles_n: tl.constexpr = tl.cdiv(416, BN)
    tile_m = tile // tiles_n
    tile_n = tile - tile_m * tiles_n
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in tl.range(0, 80, BK, num_stages=3):
        inner = start + tl.arange(0, BK)
        a = tl.load(
            panel + batch * batch_stride_p
            + rows[:, None] * row_stride_p + inner[None, :] * col_stride_p,
            mask=(rows[:, None] < 416) & (inner[None, :] < 80), other=0.0,
        )
        b = tl.load(
            transformed + batch * 80 * 416
            + inner[:, None] * 416 + cols[None, :],
            mask=(inner[:, None] < 80) & (cols[None, :] < 416), other=0.0,
        )
        acc += tl.dot(a, b, input_precision="tf32x3")
    address = (
        active + batch * batch_stride_a
        + rows[:, None] * row_stride_a + cols[None, :]
    )
    mask = (rows[:, None] < 416) & (cols[None, :] < 416)
    old = tl.load(address, mask=mask, other=0.0)
    tl.store(address, old - acc, mask=mask)


@torch.no_grad()
def replay80_x3(active, panel, triangular):
    transformed = torch.empty((panel.shape[0], 80, 416), device=panel.device)
    _left80_x3[(panel.shape[0], triton.cdiv(80, 64) * triton.cdiv(416, 128))](
        triangular, panel, transformed,
        triangular.stride(0), triangular.stride(1),
        panel.stride(0), panel.stride(1), panel.stride(2),
        BM=64, BN=128, BK=32, num_warps=8, num_stages=3,
    )
    _update80_x3[(panel.shape[0], triton.cdiv(416, 128) ** 2)](
        active, panel, transformed,
        active.stride(0), active.stride(1),
        panel.stride(0), panel.stride(1), panel.stride(2),
        BM=128, BN=128, BK=32, num_warps=8, num_stages=3,
    )


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build(with_trailing):
    label = "x3_trailing" if with_trailing else "x3"
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered_qr_active176_compact (", f"def e1082_{label} (", 1
    )
    replay = '''            transformed =triangular .mT @panel .mT 
            torch .baddbmm (active ,panel ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active ,)
'''
    if source.count(replay) != 1:
        raise RuntimeError("replay80 anchor changed")
    source = source.replace(replay, "            replay80_x3 (active ,panel ,triangular )\n", 1)
    if with_trailing:
        trailing = '''            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
'''
        if source.count(trailing) != 1:
            raise RuntimeError("trailing anchor changed")
        source = source.replace(
            trailing,
            '            torch .set_float32_matmul_precision ("high")\n'
            + trailing
            + '            torch .set_float32_matmul_precision ("highest")\n',
            1,
        )
    namespace = dict(sub.__dict__)
    namespace["replay80_x3"] = replay80_x3
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e1082_{label}"]


CANDIDATES = {"x3": build(False), "x3_trailing": build(True)}


@contextmanager
def patched(mode):
    sub._clustered_qr_active176_compact = ORIGINAL if mode is None else CANDIDATES[mode]
    try:
        yield
    finally:
        sub._clustered_qr_active176_compact = ORIGINAL


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, mode, pairs=24):
    for local in (None, mode, mode, None):
        output = parent(data, local); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (None, mode) if not index & 1 else (mode, None)
        row = {local: elapsed(lambda local=local: parent(data, local)) for local in order}
        base.append(row[None]); trial.append(row[mode]); savings.append(row[None] - row[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    data = matrix()
    rows = {}
    for mode in CANDIDATES:
        output = parent(data, mode)
        checker = list(check_implementation(data, output)); del output
        timing = paired(data, mode) if checker[0] else None
        rows[mode] = {"checker": checker, "timing": timing}
        print(mode, rows[mode], flush=True)
    selected = max(
        (mode for mode, row in rows.items() if row["timing"] is not None),
        key=lambda mode: rows[mode]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if selected and rows[selected]["timing"]["paired_saving_median_ms"] >= 0.2:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix(rotation); output = parent(local, selected)
            row = {"rotation": rotation, "checker": list(check_implementation(local, output))}
            rotations.append(row); del local, output
            print(row, flush=True)
            if not row["checker"][0]: break
    result = {
        "experiment": "E1082b clustered replay80 TF32x3 large tiles",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "selected": selected,
        "rotations": rotations,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
