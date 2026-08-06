"""Research-only cluster fusion of P=A@V and compact-WY companion."""

from __future__ import annotations

import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.tmp_n352_fused_companion_update import SOURCE as BASE_SOURCE


NAME = "tmp_n352_product_companion_cluster6"


def source() -> str:
    src = BASE_SOURCE.replace(
        "p[index] = global_row < N ? product[pb + global_row * K + k] : 0.0f;",
        "p[index] = 0.0f;",
        1,
    )
    marker = "  __syncthreads();\n\n  for (int index = tid; index < K * K;"
    producer = r'''  __syncthreads();
  const int producer_row_tiles = rank == 5 ? 2 : 4;
  const int producer_tiles = producer_row_tiles * 2;
  if (warp < producer_tiles) {
    const int row_tile = warp >> 1;
    const int col_tile = warp & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int local_k = 0; local_k < panel_rows; local_k += 8) {
      const int global_k = active_start + local_k;
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> a, ah, al;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> b, bh, bl;
      wmma::load_matrix_sync(
          a, matrix + mb + (rank * ROWS + row_tile * 16) * N + global_k, N);
      wmma::load_matrix_sync(
          b, panel + vb + local_k + col_tile * 16 * panel_rows, panel_rows);
      #pragma unroll
      for (int e = 0; e < a.num_elements; ++e) {
        const float x = a.x[e];
        const float hi = wmma::__float_to_tf32(x);
        ah.x[e] = hi;
        al.x[e] = wmma::__float_to_tf32(x - hi);
      }
      #pragma unroll
      for (int e = 0; e < b.num_elements; ++e) {
        const float x = b.x[e];
        const float hi = wmma::__float_to_tf32(x);
        bh.x[e] = hi;
        bl.x[e] = wmma::__float_to_tf32(x - hi);
      }
      wmma::mma_sync(acc, ah, bh, acc);
      wmma::mma_sync(acc, al, bh, acc);
      wmma::mma_sync(acc, ah, bl, acc);
    }
    wmma::store_matrix_sync(
        p + row_tile * 16 * K + col_tile * 16,
        acc, K, wmma::mem_row_major);
  }
  __syncthreads();

  for (int index = tid; index < K * K;'''
    if marker not in src:
        raise RuntimeError("producer insertion marker changed")
    src = src.replace(marker, producer, 1)
    begin = src.index("  // WMMA shared loads")
    end = src.rindex("\n}")
    store = r'''  for (int index = tid; index < ROWS * K; index += blockDim.x) {
    const int row = index / K;
    const int global_row = rank * ROWS + row;
    if (global_row < N)
      output[pb + global_row * K + index - row * K] = w[index];
  }'''
    src = src[:begin] + store + src[end:]
    return src.replace("tmp_n352_companion_update_cluster6", NAME)


def make_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def make_dense(kernel):
    def dense(matrix, *, precision="tf32x3", save_panels=True):
        batch,n,_=matrix.shape
        reduced=matrix.clone();qr=torch.empty_like(matrix)
        tau=torch.empty((batch,n),device=matrix.device);panels=[]
        for panel_id,panel_start in enumerate(range(0,n-32,32)):
            active=panel_start+32;rows=n-active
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
            gram=torch.bmm(v32.transpose(1,2),v32);torch.set_float32_matmul_precision(old)
            triangular=torch.empty_like(gram)
            sub._t32_kernel().launch((batch,1,1),(512,1,1),
                (gram,tau[:,panel_start:panel_start+32],triangular,n),
                shared_mem=(32*32*2+16*16)*4)
            companion=torch.empty((batch,n,32),device=matrix.device)
            kernel.launch((batch*6,1,1),(256,1,1),
                          (reduced,v32,triangular,companion,companion,active,rows))
            output=torch.empty_like(matrix);tiles=triton.cdiv(n,64)
            sub._compact_symmetric_update_kernel[(batch,tiles,tiles)](
                reduced,v32,companion,output,n,active,rows,
                block=64,use_tf32x3=True,num_warps=8,num_stages=2)
            reduced=output
            if save_panels:panels.append((active,v32,triangular))
        return reduced,panels
    return dense


def timing(fn,warmup=2,repeat=12):
    for _ in range(warmup):fn()
    torch.cuda.synchronize();out=[]
    for _ in range(repeat):
        a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();fn();b.record();torch.cuda.synchronize();out.append(a.elapsed_time(b))
    return out


def main():
    kernel=make_kernel();dense=make_dense(kernel)
    data=generate_input(60,1024,0,780007,"lapack_dense_geometric_spectrum")
    cap=[];oldleaf=sub.owned_eigh_n352
    def capture(x):cap.append(x.clone());return oldleaf(x)
    sub.owned_eigh_n352=capture;sub.custom_kernel(data.clone());sub.owned_eigh_n352=oldleaf
    leaf=cap[0];b0,p0=sub.dense_to_band32(leaf,precision="tf32x3");b1,p1=dense(leaf);torch.cuda.synchronize()
    print("band",torch.equal(b0,b1),(b0-b1).abs().max().item(),(b0-b1).abs().mean().item())
    print("panel",all(torch.equal(a[1],b[1]) and torch.equal(a[2],b[2]) for a,b in zip(p0,p1)))
    bt=timing(lambda:sub.dense_to_band32(leaf,precision="tf32x3"));nt=timing(lambda:dense(leaf))
    print("base",bt,statistics.median(bt));print("new",nt,statistics.median(nt))
    olddense=sub.dense_to_band32;sub.dense_to_band32=dense
    out=sub.custom_kernel(data.clone());print("check",check_implementation(data,out))
    ft=timing(lambda:sub.custom_kernel(data.clone()));print("full",ft,statistics.median(ft))
    sub.dense_to_band32=olddense


if __name__=="__main__":main()
