"""E1530: rank312 mixed dense/PSD leaf plus a local 16x16 zero-boundary RR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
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
from research import e1053_mixed512_rank312_pdl as rank312


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "762521adb8c1a541167179e90463e47eb76c400d1166820b646deae10f8ceb03"
OUTPUT = ROOT / "results/e1530_mixed512_rank312_rr16.json"
ORIGINAL = sub.mixed_dense_fast
RANK = 312
EXTRA = 8
_ORDER_NAME = "e1531_rank312_rr16_order"
_RISK_NAME = "e1532_gram_affine_risk512"
_SOLVE2_NAME = "e1533_solve312_cluster2_mgs2"
_RISK_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(1024, 1)
void e1532_gram_affine_risk512(
    float* __restrict__ gram, int* __restrict__ risk, int batch) {
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  __shared__ int any;
  if (tid == 0) any = 0;
  __syncthreads();
  bool local = false;
  float* base = gram + (long long)matrix * 512 * 512;
  for (int index = tid; index < 512 * 512; index += 1024) {
    const int row = index >> 9;
    const int column = index & 511;
    const float value = base[index];
    const float identity = row == column ? 1.0f : 0.0f;
    local |= fabsf(value - identity) > 0.08f;
    base[index] = -0.5f * value + (row == column ? 1.5f : 0.0f);
  }
  if (__any_sync(0xffffffffu, local) && (tid & 31) == 0) atomicExch(&any, 1);
  __syncthreads();
  if (tid == 0) risk[matrix] = any;
}
'''
_ORDER_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(512, 2)
void e1531_rank312_rr16_order(
    const float* __restrict__ top,
    const long long* __restrict__ weak,
    const float* __restrict__ local,
    float* __restrict__ output_values,
    int* __restrict__ output_order,
    int batch) {
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  __shared__ int removed[312];
  __shared__ float active_values[320];
  __shared__ int active_sources[320];
  __shared__ int negative;
  if (tid < 312) removed[tid] = 0;
  __syncthreads();
  if (tid < 8) removed[weak[(long long)matrix * 8 + tid]] = 1;
  __syncthreads();
  if (tid == 0) {
    int top_index = 0;
    int local_index = 0;
    int count_negative = 0;
    for (int output = 0; output < 320; ++output) {
      while (top_index < 312 && removed[top_index]) ++top_index;
      const float top_value = top_index < 312
          ? top[(long long)matrix * 312 + top_index] : __int_as_float(0x7f800000);
      const float local_value = local_index < 16
          ? local[(long long)matrix * 16 + local_index] : __int_as_float(0x7f800000);
      const bool take_local = local_value <= top_value;
      const float value = take_local ? local_value : top_value;
      active_values[output] = value;
      active_sources[output] = take_local ? 312 + local_index : top_index;
      local_index += take_local;
      top_index += !take_local;
      count_negative += value < 0.0f;
    }
    negative = count_negative;
  }
  __syncthreads();
  if (tid < 512) {
    int source;
    float value;
    if (tid < negative) {
      source = active_sources[tid];
      value = active_values[tid];
    } else if (tid < negative + 192) {
      source = 328 + tid - negative;
      value = 0.0f;
    } else {
      source = active_sources[tid - 192];
      value = active_values[tid - 192];
    }
    output_order[(long long)matrix * 512 + tid] = source;
    output_values[(long long)matrix * 512 + tid] = value;
  }
}
'''


@sub.memo(maxsize=1)
def _order_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(_ORDER_SOURCE, _ORDER_NAME), _ORDER_NAME)


@sub.memo(maxsize=1)
def _risk_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(_RISK_SOURCE, _RISK_NAME), _RISK_NAME)


@sub.memo(maxsize=1)
def _solve2_kernel():
    source = sub._e147_solve320_source()
    source = source.replace("constexpr int N = 320;", "constexpr int N = 312;")
    source = source.replace("constexpr int HALF = 160;", "constexpr int HALF = 156;")
    source = source.replace(sub._E147_SOLVE320_NAME, _SOLVE2_NAME)
    source = sub._parallelize_n176_adjacent_mgs(source)
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    begin = """  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {"""
    replacement = """  #pragma unroll
  for (int mgs_sweep = 0; mgs_sweep < 2; ++mgs_sweep) {
    #pragma unroll
    for (int parity = 0; parity < 2; ++parity) {"""
    if source.count(begin) != 1:
        raise RuntimeError("MGS begin anchor changed")
    source = source.replace(begin, replacement, 1)
    end = """    __syncthreads();
  }

  // Repair the only adjacent pair split across ranks when it is tight."""
    end_replacement = """      __syncthreads();
    }
  }

  // Repair the only adjacent pair split across ranks when it is tight."""
    if source.count(end) != 1:
        raise RuntimeError("MGS end anchor changed")
    source = source.replace(end, end_replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, _SOLVE2_NAME), _SOLVE2_NAME)


@torch.no_grad()
def owned312_mgs2(matrix):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, RANK), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    rank312.reduce_kernel().launch(
        (batch, 1, 1), (1024, 1, 1),
        (matrix, saved, diagonal, off, timers), shared_mem=rank312.REDUCE_SHARED,
    )
    _solve2_kernel().launch_pdl(
        (batch * 2, 1, 1), (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=rank312.SOLVE_SHARED,
    )
    return rank312.old_rank312.replay(vectors, saved), values


@triton.jit
def _direct_merge_kernel(
    top, local, tail, order, output_q, total,
    top_batch_stride: tl.constexpr, top_row_stride: tl.constexpr,
    local_batch_stride: tl.constexpr, local_row_stride: tl.constexpr,
    tail_batch_stride: tl.constexpr, tail_row_stride: tl.constexpr,
    order_stride: tl.constexpr, RK: tl.constexpr, EX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (512 * 512)
    element = offsets - matrix * 512 * 512
    row = element // 512
    column = element - row * 512
    source = tl.load(order + matrix * order_stride + column, mask=mask, other=0)
    top_value = tl.load(
        top + matrix * top_batch_stride + row * top_row_stride + source,
        mask=mask & (source < RK), other=0.0,
    )
    local_column = source - RK
    local_value = tl.load(
        local + matrix * local_batch_stride + row * local_row_stride + local_column,
        mask=mask & (source >= RK) & (source < RK + 2 * EX), other=0.0,
    )
    tail_column = source - (RK + 2 * EX)
    tail_value = tl.load(
        tail + matrix * tail_batch_stride + row * tail_row_stride + tail_column,
        mask=mask & (source >= RK + 2 * EX), other=0.0,
    )
    value = tl.where(
        source < RK, top_value,
        tl.where(source < RK + 2 * EX, local_value, tail_value),
    )
    tl.store(output_q + offsets, value, mask=mask)


@triton.jit
def _gram_affine_risk_kernel(
    gram, risk, N: tl.constexpr, BLOCK: tl.constexpr,
):
    matrix = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N * N
    row = offsets // N
    column = offsets - row * N
    value = tl.load(gram + matrix * N * N + offsets, mask=mask, other=0.0)
    diagonal = row == column
    error = value - diagonal.to(tl.float32)
    hit = tl.max(tl.where(mask & (tl.abs(error) > 0.03), 1, 0), axis=0)
    tl.atomic_or(risk + matrix, hit)
    affine = -0.5 * value + tl.where(diagonal, 1.5, 0.0)
    tl.store(gram + matrix * N * N + offsets, affine, mask=mask)


@torch.no_grad()
def direct_merge(top, window, tail, top_values, weak, local_values):
    batch = top.shape[0]
    vectors = torch.empty((batch, 512, 512), device=top.device)
    values = torch.empty((batch, 512), device=top.device)
    order = torch.empty((batch, 512), device=top.device, dtype=torch.int32)
    _order_kernel().launch(
        (batch, 1, 1), (512, 1, 1),
        (top_values, weak, local_values, values, order, batch),
    )
    total = vectors.numel()
    _direct_merge_kernel[(triton.cdiv(total, 4096),)](
        top, window, tail, order, vectors, total,
        top.stride(0), top.stride(1), window.stride(0), window.stride(1),
        tail.stride(0), tail.stride(1), order.stride(0), BLOCK=4096,
        RK=RANK, EX=EXTRA,
        num_warps=8, num_stages=1,
    )
    return vectors, values


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(
    data, *, hybrid_solver=None, highest_newton=False, adaptive_newton=False,
    psd_count=0,
):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :RANK])
        padded = torch.empty((batch, n, RANK + EXTRA), device=data.device)
        padded[:, :, :RANK] = basis
        padded[:, :, RANK:] = torch.eye(n, device=data.device)[:, RANK:RANK + EXTRA]
        complete = sub.mixed_qr_active(padded.contiguous(), complete=True, module=None)
        top = complete[:, :, :RANK]
        extra = complete[:, :, RANK:RANK + EXTRA]
        tail = complete[:, :, RANK + EXTRA:]
        projected = top.mT @ data @ top
        rotation, top_values = rank312.owned(projected)
        if psd_count:
            psd_rotation = rotation[-psd_count:, :, :32].contiguous()
            psd_gram = psd_rotation.mT @ psd_rotation
            psd_gram.mul_(-0.5)
            psd_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            rotation = rotation.clone()
            rotation[-psd_count:, :, :32] = psd_rotation @ psd_gram
        top = top @ rotation

        weak = top_values.abs().topk(EXTRA, dim=1, largest=False).indices
        selected = top.gather(2, weak[:, None, :].expand(-1, n, -1))
        window = torch.cat((selected, extra), dim=2)
        local = window.mT @ (data @ window)
        local = 0.5 * (local + local.mT)
        local_rotation, local_values = sub._e951_n16_eigh(local)
        window = window @ local_rotation

        vectors, values = direct_merge(top, window, tail, top_values, weak, local_values)

        if highest_newton:
            torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        if adaptive_newton:
            risk = torch.empty((batch,), device=data.device, dtype=torch.int32)
            _risk_kernel().launch(
                (batch, 1, 1), (1024, 1, 1), (gram, risk, batch)
            )
            risk = risk != 0
        else:
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        if adaptive_newton and bool(risk.any().item()):
            selected_vectors = vectors[risk].contiguous()
            correction = selected_vectors.mT @ selected_vectors
            correction.mul_(-0.5)
            correction.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors.clone()
            vectors[risk] = selected_vectors @ correction
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled, highest=False, adaptive=False, psd_count=0):
    if enabled:
        sub.mixed_dense_fast = lambda data, *, hybrid_solver=None: candidate(
            data, hybrid_solver=hybrid_solver, highest_newton=highest,
            adaptive_newton=adaptive, psd_count=psd_count,
        )
    else:
        sub.mixed_dense_fast = ORIGINAL
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL


def parent(data, enabled, highest=False, adaptive=False, psd_count=0):
    with patched(enabled, highest, adaptive, psd_count):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, enabled, highest=False, adaptive=False, psd_count=0):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = parent(data, enabled, highest, adaptive, psd_count)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


def elapsed(fn):
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs=32):
    for _ in range(4):
        a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if index % 2 == 0 else (("b", b), ("a", a))
        local = {name: elapsed(fn) for name, fn in order}
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def route_psd_count(data):
    stats = sub._e153_fused_n512_stats(data)
    route_ids = torch.empty((data.shape[0],), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route_ids, counts, batch=data.shape[0],
        BLOCK=triton.next_power_of_2(data.shape[0]), num_warps=8, num_stages=1,
    )
    return int(counts[7].item())


@torch.no_grad()
def capture_unified(data):
    captured = []

    def wrapper(matrix, *, hybrid_solver=None):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = mixed()
    actual_psd_count = route_psd_count(actual)
    unified = capture_unified(actual)
    modes = ("high", "adaptive", "highest")
    first = {}
    for mode in modes:
        highest = mode == "highest"
        output, calls = audited(
            actual, True, highest, mode == "adaptive", actual_psd_count
        )
        first[mode] = {
            "checker": list(check_implementation(actual, output)),
            "exact_calls": calls,
        }
        print(mode, first[mode], flush=True)
    viable = [mode for mode in modes if first[mode]["checker"][0]]
    if not viable:
        result = {"experiment": "E1530 rank312+RR16", "first": first, "decision": "NO_GO"}
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return
    timings = {
        mode: paired(
            lambda: ORIGINAL(unified),
            lambda mode=mode: candidate(
                unified, highest_newton=(mode == "highest"),
                adaptive_newton=(mode == "adaptive"), psd_count=actual_psd_count,
            ),
            24,
        )
        for mode in viable
    }
    selected = max(
        viable, key=lambda mode: timings[mode]["paired_saving_median_ms"]
    )
    audits = []
    for rotation in (None, 3, 17, 31, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703):
        data = actual if rotation is None else mixed(rotation)
        local_psd_count = actual_psd_count if rotation is None else route_psd_count(data)
        base, base_calls = audited(data, False)
        output, calls = audited(
            data, True, selected == "highest", selected == "adaptive",
            local_psd_count,
        )
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, output)),
            "base_exact_calls": base_calls,
            "candidate_exact_calls": calls,
        }
        audits.append(row)
        print(row, flush=True)
        if not row["candidate_checker"][0]:
            break
    safe = len(audits) == 13 and all(
        row["candidate_checker"][0]
        and row["base_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    parent_timing = paired(
        lambda: parent(actual, False),
        lambda: parent(
            actual, True, selected == "highest", selected == "adaptive",
            actual_psd_count,
        ),
        40,
    ) if safe else None
    result = {
        "experiment": "E1530 mixed512 rank312 plus RR16",
        "submission_sha256": EXPECTED,
        "unified_shape": list(unified.shape),
        "first": first,
        "stage_timings": timings,
        "selected": selected,
        "audits": audits,
        "parent_timing": parent_timing,
        "decision": "PROMOTION_CANDIDATE" if (
            parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.12
            and parent_timing["wins"] >= 28
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
