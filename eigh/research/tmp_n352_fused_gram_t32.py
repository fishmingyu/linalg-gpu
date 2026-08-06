"""Research-only fusion of per-panel V.T@V and compact-WY T32 build."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


NAME = "tmp_n352_fused_gram_t32"
SOURCE = sub._N352_GAU_T_SOURCE + r'''
extern "C" __global__ __launch_bounds__(512, 1)
void tmp_n352_fused_gram_t32(
    const float* __restrict__ panel,
    const float* __restrict__ tau,
    float* __restrict__ output,
    int panel_rows,
    long long tau_stride) {
  constexpr int K = 32;
  const int tid = threadIdx.x;
  const int batch = blockIdx.x;
  const long long pb = (long long)batch * panel_rows * K;
  const float* tau_b = tau + (long long)batch * tau_stride;
  float* out_b = output + (long long)batch * K * K;
  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + K * K;
  float* mid = inverse + K * K;

  for (int index = tid; index < K * K; index += blockDim.x) {
    const int row = index / K;
    const int col = index - row * K;
    float value = 0.0f;
    if (col < row) {
      for (int k = 0; k < panel_rows; ++k)
        value = fmaf(panel[pb + k + (long long)row * panel_rows],
                     panel[pb + k + (long long)col * panel_rows], value);
    }
    lower[index] = value;
  }
  __syncthreads();
  build_t32_inverse_block<K>(lower, tau_b, inverse, mid);
  __syncthreads();
  if (tid < K * K / 8) {
    const int row = tid / (K / 8);
    const int col = (tid - row * (K / 8)) * 8;
    float values[8];
    #pragma unroll
    for (int item = 0; item < 8; ++item)
      values[item] = col + item <= row ? inverse[row * K + col + item] : 0.0f;
    stg_f32<8>(out_b + row * K + col, values);
  }
}
'''


def make_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def make_dense(kernel):
    original = sub.dense_to_band32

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
            triangular=torch.empty((batch,32,32),device=matrix.device)
            kernel.launch((batch,1,1),(512,1,1),
                          (v32,tau[:,panel_start:panel_start+32],triangular,rows,n),
                          shared_mem=(32*32*2+16*16)*4)
            reduced=sub._compact_block_update(
                reduced,v32,triangular,active_start=active,precision=precision)
            if save_panels:panels.append((active,v32,triangular))
        return reduced,panels
    return dense


def timing(fn,warmup=3,repeat=15):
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
    print("v_exact",all(torch.equal(a[1],b[1]) for a,b in zip(p0,p1)),
          "t_max",max((a[2]-b[2]).abs().max().item() for a,b in zip(p0,p1)))
    bt=timing(lambda:sub.dense_to_band32(leaf,precision="tf32x3"));nt=timing(lambda:dense(leaf))
    print("base",bt,statistics.median(bt));print("new",nt,statistics.median(nt))
    olddense=sub.dense_to_band32;sub.dense_to_band32=dense
    out=sub.custom_kernel(data.clone());print("check",check_implementation(data,out))
    ft=timing(lambda:sub.custom_kernel(data.clone()),warmup=2,repeat=12);print("full",ft,statistics.median(ft))
    sub.dense_to_band32=olddense


if __name__=="__main__":main()
