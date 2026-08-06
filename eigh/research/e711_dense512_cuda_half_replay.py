"""Dense512 active320 QR: grouped CUDA WMMA replay without Q casts."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL_QR = sub.mixed_qr_active
ROTATIONS = (None, 17, 5907, 99173, 20260703)
SHARED_BYTES = (2 * 64 * 16 * 2) + 64 * 64 * 4


CUDA_SOURCE = r'''
#include <cuda_fp16.h>
#include <mma.h>
using namespace nvcuda;

template <bool TRANSPOSE_A, bool UPDATE>
__device__ __forceinline__ void grouped_tile(
    const __half* __restrict__ v,
    const float* __restrict__ bptr,
    float* __restrict__ output,
    int batch_count, int M, int N, int K,
    long long svb, long long svr, long long svw,
    long long sbb, long long sbr, long long sbc,
    long long sob, long long sor, long long soc) {
  constexpr int TILE = 64;
  constexpr int STEP = 16;
  const int tiles_m = (M + TILE - 1) / TILE;
  const int tiles_n = (N + TILE - 1) / TILE;
  int linear = blockIdx.x;
  const int tile_n = linear % tiles_n;
  linear /= tiles_n;
  const int tile_m = linear % tiles_m;
  const int batch = linear / tiles_m;
  if (batch >= batch_count) return;
  const int m0 = tile_m * TILE;
  const int n0 = tile_n * TILE;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;

  extern __shared__ __align__(16) unsigned char raw[];
  __half* a = reinterpret_cast<__half*>(raw);
  __half* b = a + TILE * STEP;
  float* result = reinterpret_cast<float*>(b + STEP * TILE);

  wmma::fragment<wmma::accumulator,16,16,16,float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);
  const int fragment0 = warp * 2;
  const int fragment1 = fragment0 + 1;
  const int ar0 = (fragment0 >> 2) * 16;
  const int ac0 = (fragment0 & 3) * 16;
  const int ar1 = (fragment1 >> 2) * 16;
  const int ac1 = (fragment1 & 3) * 16;

  for (int k0 = 0; k0 < K; k0 += STEP) {
    for (int index = tid; index < TILE * STEP; index += blockDim.x) {
      const int row = index / STEP;
      const int inner = index - row * STEP;
      const int gm = m0 + row;
      const int gk = k0 + inner;
      __half value = __float2half_rn(0.0f);
      if (gm < M && gk < K) {
        const long long address = TRANSPOSE_A
            ? (long long)batch * svb + (long long)gk * svr + (long long)gm * svw
            : (long long)batch * svb + (long long)gm * svr + (long long)gk * svw;
        value = v[address];
      }
      a[index] = value;
    }
    for (int index = tid; index < STEP * TILE; index += blockDim.x) {
      const int inner = index / TILE;
      const int column = index - inner * TILE;
      const int gk = k0 + inner;
      const int gn = n0 + column;
      float value = 0.0f;
      if (gk < K && gn < N)
        value = bptr[(long long)batch * sbb + (long long)gk * sbr + (long long)gn * sbc];
      b[index] = __float2half_rn(value);
    }
    __syncthreads();
    wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af0, af1;
    wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf0, bf1;
    wmma::load_matrix_sync(af0, a + ar0 * STEP, STEP);
    wmma::load_matrix_sync(bf0, b + ac0, TILE);
    wmma::load_matrix_sync(af1, a + ar1 * STEP, STEP);
    wmma::load_matrix_sync(bf1, b + ac1, TILE);
    wmma::mma_sync(acc0, af0, bf0, acc0);
    wmma::mma_sync(acc1, af1, bf1, acc1);
    __syncthreads();
  }
  wmma::store_matrix_sync(result + ar0 * TILE + ac0, acc0, TILE, wmma::mem_row_major);
  wmma::store_matrix_sync(result + ar1 * TILE + ac1, acc1, TILE, wmma::mem_row_major);
  __syncthreads();
  for (int index = tid; index < TILE * TILE; index += blockDim.x) {
    const int row = index / TILE;
    const int column = index - row * TILE;
    const int gm = m0 + row;
    const int gn = n0 + column;
    if (gm < M && gn < N) {
      const long long address = (long long)batch * sob + (long long)gm * sor + (long long)gn * soc;
      if constexpr (UPDATE)
        output[address] -= result[index];
      else
        output[address] = result[index];
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 2)
void e711_half_vt_q(
    const __half* v, const float* q, float* output,
    int batch, int rows, int width, int columns,
    long long svb, long long svr, long long svw,
    long long sqb, long long sqr, long long sqc) {
  grouped_tile<true, false>(
      v, q, output, batch, width, columns, rows,
      svb, svr, svw, sqb, sqr, sqc,
      (long long)width * columns, columns, 1);
}

extern "C" __global__ __launch_bounds__(256, 2)
void e711_half_v_w_update(
    const __half* v, const float* w, float* q,
    int batch, int rows, int width, int columns,
    long long svb, long long svr, long long svw,
    long long swb, long long swr, long long swc,
    long long sqb, long long sqr, long long sqc) {
  grouped_tile<false, true>(
      v, w, q, batch, rows, columns, width,
      svb, svr, svw, swb, swr, swc, sqb, sqr, sqc);
}
'''


@functools.cache
def kernels():
    image = sub._fast_nvrtc_compile(CUDA_SOURCE, "e711_half_vt_q")
    return (sub.CUDAKernel(image, "e711_half_vt_q"),
            sub.CUDAKernel(image, "e711_half_v_w_update"))


def cuda_vt_q(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    batch, rows, width = v.shape; columns = q.shape[-1]
    output = torch.empty((batch, width, columns), device=q.device)
    tiles = batch * ((width + 63)//64) * ((columns + 63)//64)
    kernels()[0].launch((tiles,1,1),(256,1,1),(
        v,q,output,batch,rows,width,columns,
        v.stride(0),v.stride(1),v.stride(2),q.stride(0),q.stride(1),q.stride(2)),
        shared_mem=SHARED_BYTES)
    return output


def cuda_update_(q: torch.Tensor, v: torch.Tensor, w: torch.Tensor):
    batch, rows, width = v.shape; columns=q.shape[-1]
    tiles=batch*((rows+63)//64)*((columns+63)//64)
    kernels()[1].launch((tiles,1,1),(256,1,1),(
        v,w,q,batch,rows,width,columns,
        v.stride(0),v.stride(1),v.stride(2),w.stride(0),w.stride(1),w.stride(2),
        q.stride(0),q.stride(1),q.stride(2)),shared_mem=SHARED_BYTES)


def source_hash(): return hashlib.sha256((ROOT/"submission.py").read_bytes()).hexdigest()


def build_candidate():
    source=inspect.getsource(ORIGINAL_QR).replace("def mixed_qr_active(","def e711_cuda_half_replay(",1)
    source=source.replace("        nodes.append((offset, v32, triangular))",
                          "        nodes.append((offset, v32, v16, triangular))",1)
    old='''    first_replay = True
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
    new='''    first_replay = True
    for offset, v32, v16, triangular in reversed(nodes):
        active = q[:, offset:, offset:] if offset else q
        if first_replay and offset:
            transformed = triangular.mT @ v32.mT
        else:
            transformed = triangular.mT @ cuda_vt_q(v16, active)
        cuda_update_(active, v16, transformed)
        first_replay = False
'''
    if source.count(old)!=1: raise RuntimeError("replay anchor changed")
    namespace=dict(sub.__dict__);namespace.update(cuda_vt_q=cuda_vt_q,cuda_update_=cuda_update_)
    exec(compile(source.replace(old,new,1),__file__,"exec"),namespace)
    return namespace["e711_cuda_half_replay"]


CANDIDATE=build_candidate()


def selected_qr(matrix,*,complete,module=None):
    return (CANDIDATE(matrix,complete=complete,module=module)
            if matrix.shape[-2:]==(512,320) and module is None
            else ORIGINAL_QR(matrix,complete=complete,module=module))


@contextlib.contextmanager
def patched(candidate):
    sub.mixed_qr_active=selected_qr if candidate else ORIGINAL_QR
    try: yield
    finally: sub.mixed_qr_active=ORIGINAL_QR


def matrix_for(rotation=None):
    declared=1029 if rotation is None else _combine(1029,rotation)
    return generate_input(640,512,2,benchmark_input_seed(declared),"dense")


@torch.no_grad()
def parent(matrix,candidate):
    with patched(candidate): return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=fn();b.record();b.synchronize();del o
    return float(a.elapsed_time(b))


def paired(matrix,pairs=32):
    old=lambda:parent(matrix,False);new=lambda:parent(matrix,True)
    old();new();new();old();torch.cuda.synchronize();a=[];b=[];s=[]
    for i in range(pairs):
        order=((False,old),(True,new));order=tuple(reversed(order)) if i&1 else order;row={}
        for label,fn in order:row[label]=elapsed(fn)
        a.append(row[False]);b.append(row[True]);s.append(row[False]-row[True])
    return {"production_median_ms":statistics.median(a),"candidate_median_ms":statistics.median(b),
            "saving_median_ms":statistics.median(s),"wins":sum(x>0 for x in s),"pairs":pairs,
            "production_samples":a,"candidate_samples":b,"savings":s}


@torch.no_grad()
def main():
    if source_hash()!=EXPECTED_HASH:raise RuntimeError(source_hash())
    checks=[];actual=None;strict=True
    for rotation in ROTATIONS:
        matrix=matrix_for(rotation);actual=matrix if actual is None else actual
        output=parent(matrix,True);check=check_implementation(matrix,output)
        finite=bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        row={"rotation":rotation,"check":check,"finite":finite};checks.append(row);print(row,flush=True)
        strict &= bool(check[0] and finite)
        if not strict:break
    timing=paired(actual) if strict else None
    result={"experiment":"E711 dense512 grouped CUDA half replay","source_hash":source_hash(),
            "checks":checks,"parent32":timing,"decision":"PROMOTE" if timing and
            timing["saving_median_ms"]>=0.3 and timing["wins"]>=24 else "NO_GO"}
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results/e711_dense512_cuda_half_replay.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":main()
