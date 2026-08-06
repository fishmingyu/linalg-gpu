"""E933: tensor-core rank-8 trailing update in the batched n320 reducer.

The four Householder reflectors and all scalar decisions remain FP32.  Only
the panel's final A -= V W^T + W V^T update uses one m16n16k8 TF32 MMA per
lower-triangular tile.  The enclosing n512 route retains its FP32 Newton step.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
OUTPUT = ROOT / "results/e933_n320_tf32_trailing_update_15afe4da.json"
NAME = "e933_reduce320_block4_tf32_update"
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891)
ORIGINAL_LEAF = sub.owned_eigh_n320
N = 320
TRI = N * (N + 1) // 2
SHARED_BYTES = sub._E147_REDUCE320_SHARED_BYTES + 8 * 16 * 16 * 4


@functools.cache
def kernel():
    source = sub._e147_reduce320_source()
    source = source.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <mma.h>\nnamespace wmma = nvcuda::wmma;",
        1,
    ).replace(sub._E147_REDUCE320_NAME, NAME, 1)
    allocation = (
        " float*coeff_a=scratch+32,*coeff_b=coeff_a+B;"
    )
    replacement = (
        allocation
        + "\n float*mma_tiles=coeff_b+B;"
    )
    if source.count(allocation) != 1:
        raise RuntimeError("n320 shared allocation anchor changed")
    source = source.replace(allocation, replacement, 1)
    old = r'''  int begin=panel+count,length=N-begin;
  constexpr int PAIRS=16,ROWS=64;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i){
     int gr=begin+i,gc=begin+j;
     float value=a[gr*(gr+1)/2+gc];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
     a[gr*(gr+1)/2+gc]=value;
     if(j+1<length&&j+1<=i){
      ++gc;
      value=a[gr*(gr+1)/2+gc];
      #pragma unroll
      for(int h=0;h<B;++h)if(h<count)
        value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
      a[gr*(gr+1)/2+gc]=value;
     }
    }
   }
  __syncthreads();'''
    new = r'''  int begin=panel+count,length=N-begin;
  // Eight warps independently own lower-triangular 16x16 tiles.  Their
  // 1-KiB scratch first holds A/B TF32 operands and is overwritten by the
  // FP32 accumulator after mma_sync, so the large packed triangle remains
  // resident in the same CTA.
  if(warp<8){
   float*tile=mma_tiles+warp*16*16;
   int tiles=(length+15)/16;
   int tile_count=tiles*(tiles+1)/2;
   for(int tile_id=warp;tile_id<tile_count;tile_id+=8){
    int tile_row=(int)((sqrtf(8.f*tile_id+1.f)-1.f)*.5f);
    while((tile_row+1)*(tile_row+2)/2<=tile_id)++tile_row;
    while(tile_row*(tile_row+1)/2>tile_id)--tile_row;
    int tile_col=tile_id-tile_row*(tile_row+1)/2;
    float*tile_a=tile;
    float*tile_b=tile+16*8;
    for(int index=lane;index<16*8;index+=32){
     int local_row=index/8,k=index-local_row*8;
     int global_row=begin+tile_row*16+local_row;
     float value=0.f;
     if(global_row<N){
      if(k<B&&k<count)value=V[k*N+global_row];
      else if(k>=B&&k<B+count)value=W[(k-B)*N+global_row];
     }
     tile_a[index]=value;
    }
    for(int index=lane;index<16*8;index+=32){
     int local_col=index/8,k=index-local_col*8;
     int global_col=begin+tile_col*16+local_col;
     float value=0.f;
     if(global_col<N){
      if(k<B&&k<count)value=W[k*N+global_col];
      else if(k>=B&&k<B+count)value=V[(k-B)*N+global_col];
     }
     // matrix_b is column-major: consecutive k values form one column.
     tile_b[index]=value;
    }
    __syncwarp();
    wmma::fragment<wmma::matrix_a,16,16,8,
                   wmma::precision::tf32,wmma::row_major> af;
    wmma::fragment<wmma::matrix_b,16,16,8,
                   wmma::precision::tf32,wmma::col_major> bf;
    wmma::fragment<wmma::accumulator,16,16,8,float> cf;
    wmma::load_matrix_sync(af,tile_a,8);
    wmma::load_matrix_sync(bf,tile_b,8);
    wmma::fill_fragment(cf,0.f);
    wmma::mma_sync(cf,af,bf,cf);
    wmma::store_matrix_sync(tile,cf,16,wmma::mem_row_major);
    __syncwarp();
    for(int index=lane;index<16*16;index+=32){
     int local_row=index/16,local_col=index-local_row*16;
     int i=tile_row*16+local_row,j=tile_col*16+local_col;
     if(i<length&&j<length&&j<=i){
      int gr=begin+i,gc=begin+j;
      a[gr*(gr+1)/2+gc]-=tile[index];
     }
    }
    __syncwarp();
   }
  }
  __syncthreads();'''
    if source.count(old) != 1:
        raise RuntimeError("n320 trailing update anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def candidate_leaf(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=SHARED_BYTES,
    )
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(candidate: bool):
    sub.owned_eigh_n320 = candidate_leaf if candidate else ORIGINAL_LEAF
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


@torch.no_grad()
def stage(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.mixed_dense_fast(matrix)


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(rotation: int | None = None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def capture_unified(actual: torch.Tensor):
    original = sub.mixed_dense_fast
    captured = {}

    def wrapper(matrix: torch.Tensor, *, hybrid_solver=None):
        captured["matrix"] = matrix.detach().clone()
        return original(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = wrapper
    try:
        sub.custom_kernel(actual)
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = original
    return captured["matrix"]


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs: int) -> dict:
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def checked(function, matrix: torch.Tensor) -> dict:
    try:
        output = function()
        torch.cuda.synchronize()
        return {
            "checker": list(check_implementation(matrix, output)),
            "finite": bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            ),
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {"checker": [False, repr(error)], "finite": False}


def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    limit = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    if SHARED_BYTES > limit:
        raise RuntimeError(f"shared memory {SHARED_BYTES} > {limit}")
    kernel()
    actual = matrix_for()
    unified = capture_unified(actual)
    if tuple(unified.shape) != (331, 512, 512):
        raise RuntimeError(f"route drift: {unified.shape}")
    stage_checks = {
        "baseline": checked(lambda: stage(unified, False), unified),
        "candidate": checked(lambda: stage(unified, True), unified),
    }
    stage_safe = bool(
        stage_checks["candidate"]["checker"][0]
        and stage_checks["candidate"]["finite"]
    )
    stage_timing = paired(
        lambda: stage(unified, False),
        lambda: stage(unified, True),
        24,
    ) if stage_safe else None

    rows = []
    all_safe = stage_safe
    if stage_timing and stage_timing["paired_saving_median_ms"] >= 0.30:
        for rotation in (None,) + ROTATIONS:
            data = actual if rotation is None else matrix_for(rotation)
            old = checked(lambda: parent(data, False), data)
            new = checked(lambda: parent(data, True), data)
            safe = bool(new["checker"][0] and new["finite"])
            rows.append(
                {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
            )
            all_safe &= safe
            print(rotation, safe, new, flush=True)
            if not safe:
                break
    else:
        all_safe = False

    parent_timing = paired(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        24,
    ) if all_safe else None
    result = {
        "experiment": "E933 n320 block4 TF32 tensor-core trailing update",
        "submission_sha256": digest,
        "shared_bytes": SHARED_BYTES,
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "rows": rows,
        "all_safe": all_safe,
        "parent_timing": parent_timing,
        "decision": (
            "PROMOTE"
            if parent_timing
            and parent_timing["paired_saving_median_ms"] >= 0.20
            and parent_timing["wins"] >= 18
            else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
