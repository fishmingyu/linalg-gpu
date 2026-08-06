"""Dense512 active320 QR: cast-free half-MMA replay with FP32 Q storage."""

from __future__ import annotations

import contextlib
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL_QR = sub.mixed_qr_active
ROTATIONS = (None, 17, 5907, 99173, 20260703)


@triton.jit
def _v16t_q32(
    v, q, output,
    stride_vb: tl.constexpr, stride_vr: tl.constexpr, stride_vw: tl.constexpr,
    stride_qb: tl.constexpr, stride_qr: tl.constexpr, stride_qc: tl.constexpr,
    R: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    m = tile_m * BM + tl.arange(0, BM)
    n = tile_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), tl.float32)
    for begin in tl.static_range(0, R, BK):
        rows = begin + k
        left = tl.load(
            v + batch * stride_vb + rows[None, :] * stride_vr
            + m[:, None] * stride_vw,
            mask=(m[:, None] < W) & (rows[None, :] < R), other=0.0,
        )
        right = tl.load(
            q + batch * stride_qb + rows[:, None] * stride_qr
            + n[None, :] * stride_qc,
            mask=(rows[:, None] < R) & (n[None, :] < C), other=0.0,
        ).to(tl.float16)
        accumulator += tl.dot(left, right)
    tl.store(
        output + batch * W * C + m[:, None] * C + n[None, :],
        accumulator,
        mask=(m[:, None] < W) & (n[None, :] < C),
    )


@triton.jit
def _q32_minus_v16_w32(
    q, v, w,
    stride_qb: tl.constexpr, stride_qr: tl.constexpr, stride_qc: tl.constexpr,
    stride_vb: tl.constexpr, stride_vr: tl.constexpr, stride_vw: tl.constexpr,
    stride_wb: tl.constexpr, stride_wr: tl.constexpr, stride_wc: tl.constexpr,
    R: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    m = tile_m * BM + tl.arange(0, BM)
    n = tile_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), tl.float32)
    for begin in tl.static_range(0, W, BK):
        inner = begin + k
        left = tl.load(
            v + batch * stride_vb + m[:, None] * stride_vr
            + inner[None, :] * stride_vw,
            mask=(m[:, None] < R) & (inner[None, :] < W), other=0.0,
        )
        right = tl.load(
            w + batch * stride_wb + inner[:, None] * stride_wr
            + n[None, :] * stride_wc,
            mask=(inner[:, None] < W) & (n[None, :] < C), other=0.0,
        ).to(tl.float16)
        accumulator += tl.dot(left, right)
    address = (
        q + batch * stride_qb + m[:, None] * stride_qr
        + n[None, :] * stride_qc
    )
    mask = (m[:, None] < R) & (n[None, :] < C)
    current = tl.load(address, mask=mask, other=0.0)
    tl.store(address, current - accumulator, mask=mask)


def half_vt_q(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    batch, rows, width = v.shape
    columns = q.shape[-1]
    output = torch.empty((batch, width, columns), device=q.device)
    _v16t_q32[(batch, triton.cdiv(width, 128), triton.cdiv(columns, 64))](
        v, q, output,
        stride_vb=v.stride(0), stride_vr=v.stride(1), stride_vw=v.stride(2),
        stride_qb=q.stride(0), stride_qr=q.stride(1), stride_qc=q.stride(2),
        R=rows, W=width, C=columns, BM=128, BN=64, BK=32,
        num_warps=8, num_stages=2,
    )
    return output


def half_update_(q: torch.Tensor, v: torch.Tensor, w: torch.Tensor):
    batch, rows, width = v.shape
    columns = q.shape[-1]
    _q32_minus_v16_w32[(batch, triton.cdiv(rows, 128), triton.cdiv(columns, 64))](
        q, v, w,
        stride_qb=q.stride(0), stride_qr=q.stride(1), stride_qc=q.stride(2),
        stride_vb=v.stride(0), stride_vr=v.stride(1), stride_vw=v.stride(2),
        stride_wb=w.stride(0), stride_wr=w.stride(1), stride_wc=w.stride(2),
        R=rows, W=width, C=columns, BM=128, BN=64, BK=32,
        num_warps=8, num_stages=2,
    )


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL_QR).replace(
        "def mixed_qr_active(", "def e710_castfree_half_replay(", 1
    )
    source = source.replace(
        "        nodes.append((offset, v32, triangular))",
        "        nodes.append((offset, v32, v16, triangular))", 1,
    )
    old = '''    first_replay = True
    for offset, v32, triangular in reversed(nodes):
        if offset:
            # Reverse replay preserves a block-diagonal I[:offset] prefix.
            # Never multiply or rewrite that known-zero cross rectangle.
            active = q[:, offset:, offset:]
            if first_replay:
                # Q is still identity, so V.T @ I is exactly V.T.
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active)
        else:
            active = q[:, offset:, :]
            transformed = triangular.mT @ (v32.mT @ active)
        torch.baddbmm(
            active, v32, transformed, beta=1.0, alpha=-1.0, out=active
        )
        first_replay = False
'''
    new = '''    first_replay = True
    for offset, v32, v16, triangular in reversed(nodes):
        active = q[:, offset:, offset:] if offset else q
        if first_replay and offset:
            transformed = triangular.mT @ v32.mT
        else:
            transformed = triangular.mT @ half_vt_q(v16, active)
        half_update_(active, v16, transformed)
        first_replay = False
'''
    if source.count(old) != 1:
        raise RuntimeError("replay source anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace.update(half_vt_q=half_vt_q, half_update_=half_update_)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e710_castfree_half_replay"]


CANDIDATE = build_candidate()


def selected_qr(matrix, *, complete, module=None):
    if matrix.shape[-2:] == (512, 320) and module is None:
        return CANDIDATE(matrix, complete=complete, module=module)
    return ORIGINAL_QR(matrix, complete=complete, module=module)


@contextlib.contextmanager
def patched(candidate):
    sub.mixed_qr_active = selected_qr if candidate else ORIGINAL_QR
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL_QR


def matrix_for(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def paired(matrix, pairs=32):
    old=lambda:parent(matrix,False); new=lambda:parent(matrix,True)
    old();new();new();old();torch.cuda.synchronize(); a=[];b=[];s=[]
    for index in range(pairs):
        order=((False,old),(True,new)); order=tuple(reversed(order)) if index&1 else order
        row={}
        for label,function in order: row[label]=elapsed(function)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"production_median_ms":statistics.median(a),
            "candidate_median_ms":statistics.median(b),
            "saving_median_ms":statistics.median(s),"wins":sum(x>0 for x in s),
            "pairs":pairs,"production_samples":a,"candidate_samples":b,"savings":s}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH: raise RuntimeError(source_hash())
    checks=[];actual=None;strict=True
    for rotation in ROTATIONS:
        matrix=matrix_for(rotation); actual=matrix if actual is None else actual
        output=parent(matrix,True); check=check_implementation(matrix,output)
        finite=bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        row={"rotation":rotation,"check":check,"finite":finite};checks.append(row);print(row,flush=True)
        strict &= bool(check[0] and finite)
        if not strict: break
    timing=paired(actual) if strict else None
    result={"experiment":"E710 dense512 cast-free half replay BM128","source_hash":source_hash(),
            "checks":checks,"parent32":timing,
            "decision":"PROMOTE" if timing and timing["saving_median_ms"]>=0.3
            and timing["wins"]>=24 else "NO_GO"}
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results/e710_dense512_castfree_half_replay_bm128.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__": main()
