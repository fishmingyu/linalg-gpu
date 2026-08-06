"""Research-only DSM fusion of n352 compact-WY companion and update."""

from __future__ import annotations

import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input


NAME = "tmp_n352_companion_update_cluster6"
SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <mma.h>
namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

extern "C" __global__ __cluster_dims__(6, 1, 1) __launch_bounds__(256, 1)
void tmp_n352_companion_update_cluster6(
    const float* __restrict__ matrix,
    const float* __restrict__ panel,
    const float* __restrict__ triangular,
    const float* __restrict__ product,
    float* __restrict__ output,
    int active_start,
    int panel_rows) {
  constexpr int N = 352;
  constexpr int ROWS = 64;
  constexpr int K = 32;
  constexpr int COL_TILES = 22;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x / 6;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const long long mb = (long long)matrix_id * N * N;
  const long long pb = (long long)matrix_id * N * K;
  const long long vb = (long long)matrix_id * panel_rows * K;
  const long long tb = (long long)matrix_id * K * K;
  __shared__ __align__(32) float v[ROWS * K];
  __shared__ __align__(32) float p[ROWS * K];
  __shared__ __align__(32) float w[ROWS * K];
  __shared__ __align__(32) float control[4 * K * K];
  float* hpart = control;
  float* htotal = control + K * K;
  float* temp = control + 2 * K * K;
  float* correction = control + 3 * K * K;

  for (int index = tid; index < ROWS * K; index += blockDim.x) {
    const int row = index / K;
    const int k = index - row * K;
    const int global_row = rank * ROWS + row;
    const int local_row = global_row - active_start;
    v[index] = local_row >= 0 && local_row < panel_rows
        ? panel[vb + local_row + (long long)k * panel_rows] : 0.0f;
    p[index] = global_row < N ? product[pb + global_row * K + k] : 0.0f;
  }
  __syncthreads();

  for (int index = tid; index < K * K; index += blockDim.x) {
    const int i = index / K;
    const int j = index - i * K;
    float value = 0.0f;
    #pragma unroll
    for (int row = 0; row < ROWS; ++row)
      value = fmaf(v[row * K + i], p[row * K + j], value);
    hpart[index] = value;
  }
  cluster.sync();

  if (rank == 0) {
    for (int index = tid; index < K * K; index += blockDim.x) {
      float value = 0.0f;
      #pragma unroll
      for (int owner = 0; owner < 6; ++owner) {
        float* remote = cluster.map_shared_rank(hpart, owner);
        value += remote[index];
      }
      htotal[index] = value;
    }
    __syncthreads();
    for (int index = tid; index < K * K; index += blockDim.x) {
      const int i = index / K;
      const int j = index - i * K;
      float value = 0.0f;
      #pragma unroll
      for (int k = 0; k < K; ++k)
        value = fmaf(triangular[tb + i * K + k], htotal[k * K + j], value);
      temp[index] = value;
    }
    __syncthreads();
    for (int index = tid; index < K * K; index += blockDim.x) {
      const int i = index / K;
      const int j = index - i * K;
      float value = 0.0f;
      #pragma unroll
      for (int k = 0; k < K; ++k)
        value = fmaf(temp[i * K + k], triangular[tb + j * K + k], value);
      correction[index] = value;
    }
  }
  cluster.sync();
  float* remote_c = cluster.map_shared_rank(correction, 0);

  for (int index = tid; index < ROWS * K; index += blockDim.x) {
    const int row = index / K;
    const int k = index - row * K;
    float y = 0.0f;
    float vc = 0.0f;
    #pragma unroll
    for (int j = 0; j < K; ++j) {
      y = fmaf(p[row * K + j], triangular[tb + k * K + j], y);
      vc = fmaf(v[row * K + j], remote_c[j * K + k], vc);
    }
    w[index] = y - 0.5f * vc;
  }
  cluster.sync();

  // WMMA shared loads do not accept a remote-DSM address on SM100.  Stage
  // one 64-row owner at a time into the now-dead control workspace.
  float* stage_v = control;
  float* stage_w = control + 2 * K * K;
  const int row_tiles = rank == 5 ? 2 : 4;
  for (int owner = 0; owner < 6; ++owner) {
    float* remote_v = cluster.map_shared_rank(v, owner);
    float* remote_w = cluster.map_shared_rank(w, owner);
    for (int index = tid; index < ROWS * K; index += blockDim.x) {
      stage_v[index] = remote_v[index];
      stage_w[index] = remote_w[index];
    }
    __syncthreads();
    const int owner_col_tiles = owner == 5 ? 2 : 4;
    const int tile_count = row_tiles * owner_col_tiles;
    for (int tile = warp; tile < tile_count; tile += 8) {
    const int row_tile = tile / owner_col_tiles;
    const int owner_col_tile = tile - row_tile * owner_col_tiles;
    const int global_row = rank * ROWS + row_tile * 16;
    const int global_col = owner * ROWS + owner_col_tile * 16;
    const int owner_col = owner_col_tile * 16;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::load_matrix_sync(acc, matrix + mb + global_row * N + global_col,
                           N, wmma::mem_row_major);
    #pragma unroll
    for (int k0 = 0; k0 < K; k0 += 8) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> va, vah, val;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> wb, wbh, wbl;
      wmma::load_matrix_sync(va, v + row_tile * 16 * K + k0, K);
      wmma::load_matrix_sync(wb, stage_w + owner_col * K + k0, K);
      #pragma unroll
      for (int e = 0; e < va.num_elements; ++e) {
        const float x = va.x[e];
        const float hi = wmma::__float_to_tf32(x);
        vah.x[e] = hi;
        val.x[e] = wmma::__float_to_tf32(x - hi);
      }
      #pragma unroll
      for (int e = 0; e < wb.num_elements; ++e) {
        const float x = wb.x[e];
        const float hi = wmma::__float_to_tf32(x);
        wbh.x[e] = -hi;
        wbl.x[e] = -wmma::__float_to_tf32(x - hi);
      }
      wmma::mma_sync(acc, vah, wbh, acc);
      wmma::mma_sync(acc, val, wbh, acc);
      wmma::mma_sync(acc, vah, wbl, acc);

      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> wa, wah, wal;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> vb, vbh, vbl;
      wmma::load_matrix_sync(wa, w + row_tile * 16 * K + k0, K);
      wmma::load_matrix_sync(vb, stage_v + owner_col * K + k0, K);
      #pragma unroll
      for (int e = 0; e < wa.num_elements; ++e) {
        const float x = wa.x[e];
        const float hi = wmma::__float_to_tf32(x);
        wah.x[e] = hi;
        wal.x[e] = wmma::__float_to_tf32(x - hi);
      }
      #pragma unroll
      for (int e = 0; e < vb.num_elements; ++e) {
        const float x = vb.x[e];
        const float hi = wmma::__float_to_tf32(x);
        vbh.x[e] = -hi;
        vbl.x[e] = -wmma::__float_to_tf32(x - hi);
      }
      wmma::mma_sync(acc, wah, vbh, acc);
      wmma::mma_sync(acc, wal, vbh, acc);
      wmma::mma_sync(acc, wah, vbl, acc);
    }
    wmma::store_matrix_sync(output + mb + global_row * N + global_col,
                            acc, N, wmma::mem_row_major);
    }
    cluster.sync();
  }
}
'''


def make_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def make_dense(kernel):
    def dense(matrix, *, precision="tf32x3", save_panels=True):
        batch,n,_=matrix.shape
        reduced=matrix.clone(); qr=torch.empty_like(matrix)
        tau=torch.empty((batch,n),device=matrix.device); panels=[]
        for panel_id,panel_start in enumerate(range(0,n-32,32)):
            active=panel_start+32; rows=n-active
            v32=torch.empty((batch,32,rows),device=matrix.device).transpose(1,2)
            v16=torch.empty((batch,32,rows),device=matrix.device,dtype=torch.float16).transpose(1,2)
            sub._panel_kernels(n)[panel_id].launch(
                (batch*2,1,1),(128,1,1),
                (reduced[:,active:,panel_start:panel_start+32],
                 qr[:,active:,panel_start:panel_start+32],
                 tau[:,panel_start:panel_start+32],v32,v16),
                shared_mem=(rows*16+32)*4+32*8)
            if rows==32:
                factored=qr[:,active:,panel_start:panel_start+32]
                eye=torch.eye(32,device=matrix.device).expand(batch,-1,-1)
                v32=(torch.tril(factored,diagonal=-1)+eye).mT.contiguous().mT
            old=torch.get_float32_matmul_precision();torch.set_float32_matmul_precision("highest")
            gram=torch.bmm(v32.transpose(1,2),v32)
            torch.set_float32_matmul_precision(old)
            triangular=torch.empty_like(gram)
            sub._t32_kernel().launch((batch,1,1),(512,1,1),
                (gram,tau[:,panel_start:panel_start+32],triangular,n),
                shared_mem=(32*32*2+16*16)*4)
            tiles=triton.cdiv(n,64)
            product=torch.empty((batch,n,32),device=matrix.device)
            sub._compact_matrix_panel_kernel[(batch,tiles)](
                reduced,v32,product,n,active,rows,block_m=64,block_k=64,
                use_tf32x3=True,num_warps=8,num_stages=3)
            output=torch.empty_like(matrix)
            kernel.launch((batch*6,1,1),(256,1,1),
                          (reduced,v32,triangular,product,output,active,rows),
                          shared_mem=0)
            reduced=output
            if save_panels:panels.append((active,v32,triangular))
        return reduced,panels
    return dense


def timing(fn,warmup=2,repeat=12):
    for _ in range(warmup):fn()
    torch.cuda.synchronize();ts=[]
    for _ in range(repeat):
        a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();fn();b.record();torch.cuda.synchronize();ts.append(a.elapsed_time(b))
    return ts


def main():
    kernel=make_kernel(); dense=make_dense(kernel)
    data=generate_input(60,1024,0,780007,"lapack_dense_geometric_spectrum")
    cap=[];oldleaf=sub.owned_eigh_n352
    def capture(x):cap.append(x.clone());return oldleaf(x)
    sub.owned_eigh_n352=capture;sub.custom_kernel(data.clone());sub.owned_eigh_n352=oldleaf
    leaf=cap[0]
    b0,p0=sub.dense_to_band32(leaf,precision="tf32x3")
    b1,p1=dense(leaf);torch.cuda.synchronize()
    print("band",torch.equal(b0,b1),(b0-b1).abs().max().item(),
          (b0-b1).abs().mean().item())
    print("panel",all(torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]) for a,b in zip(p0,p1)))
    bt=timing(lambda:sub.dense_to_band32(leaf,precision="tf32x3"));nt=timing(lambda:dense(leaf))
    print("base",bt,statistics.median(bt));print("new",nt,statistics.median(nt))
    olddense=sub.dense_to_band32;sub.dense_to_band32=dense
    out=sub.custom_kernel(data.clone());print("check",check_implementation(data,out))
    ft=timing(lambda:sub.custom_kernel(data.clone()))
    print("full",ft,statistics.median(ft));sub.dense_to_band32=olddense


if __name__=="__main__":main()
