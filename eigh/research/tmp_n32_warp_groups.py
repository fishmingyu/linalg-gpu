"""Research-only n32 Jacobi scan with 1/2/4/8 warps per matrix."""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input


SOURCE = r'''
#include <cuda_runtime.h>

template<int WARPS>
__device__ __forceinline__ void group_sync() {
  if constexpr (WARPS == 1) __syncwarp();
  else __syncthreads();
}

template<int WARPS>
__device__ __forceinline__ void jacobi_body(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N = 32;
  constexpr int PITCH = 33;
  constexpr int NN = 1024;
  constexpr int PAIRS = 16 / WARPS;
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch) return;
  __shared__ float a[N * PITCH];
  __shared__ float q[N * PITCH];
  __shared__ int permutation[N];
  __shared__ int converged;
  const float* source = input + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += WARPS * 32) {
    const int row = linear >> 5;
    const int col = linear & 31;
    a[row * PITCH + col] = source[linear];
    q[row * PITCH + col] = row == col ? 1.0f : 0.0f;
  }
  group_sync<WARPS>();

  #pragma unroll
  for (int sweep = 0; sweep < 8; ++sweep) {
    #pragma unroll
    for (int round_id = 0; round_id < 31; ++round_id) {
      float cs[PAIRS];
      float ss[PAIRS];
      #pragma unroll
      for (int item = 0; item < PAIRS; ++item) {
        const int pair = warp + item * WARPS;
        const int p = pair == 0 ? round_id : (round_id + pair) % 31;
        const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;
        float c = 1.0f;
        float s = 0.0f;
        if (lane == 0) {
          const float app = a[p * PITCH + p];
          const float arr = a[r * PITCH + r];
          const float apr = 0.5f * (a[p * PITCH + r] + a[r * PITCH + p]);
          float tangent = 0.0f;
          if (fabsf(apr) > 1.0e-30f) {
            const float tau = (arr - app) / (2.0f * apr);
            const float sign = tau >= 0.0f ? 1.0f : -1.0f;
            tangent = sign / (fabsf(tau) + sqrtf(1.0f + tau * tau));
          }
          c = rsqrtf(1.0f + tangent * tangent);
          s = tangent * c;
        }
        cs[item] = __shfl_sync(0xffffffffu, c, 0);
        ss[item] = __shfl_sync(0xffffffffu, s, 0);
      }

      #pragma unroll
      for (int item = 0; item < PAIRS; ++item) {
        const int pair = warp + item * WARPS;
        const int p = pair == 0 ? round_id : (round_id + pair) % 31;
        const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;
        const float c = cs[item];
        const float s = ss[item];
        const float ap = a[lane * PITCH + p];
        const float ar = a[lane * PITCH + r];
        const float qp = q[lane * PITCH + p];
        const float qr = q[lane * PITCH + r];
        a[lane * PITCH + p] = c * ap - s * ar;
        a[lane * PITCH + r] = s * ap + c * ar;
        q[lane * PITCH + p] = c * qp - s * qr;
        q[lane * PITCH + r] = s * qp + c * qr;
      }
      group_sync<WARPS>();

      #pragma unroll
      for (int item = 0; item < PAIRS; ++item) {
        const int pair = warp + item * WARPS;
        const int p = pair == 0 ? round_id : (round_id + pair) % 31;
        const int r = pair == 0 ? 31 : (round_id - pair + 31) % 31;
        const float c = cs[item];
        const float s = ss[item];
        const float rp = a[p * PITCH + lane];
        const float rr = a[r * PITCH + lane];
        a[p * PITCH + lane] = c * rp - s * rr;
        a[r * PITCH + lane] = s * rp + c * rr;
      }
      group_sync<WARPS>();
    }

    if (sweep >= 4) {
      if (warp == 0) {
        float block_off = 0.0f;
        float block_scale = 0.0f;
        #pragma unroll
        for (int linear = lane; linear < NN; linear += 32) {
          const int row = linear >> 5;
          const int col = linear & 31;
          const float magnitude = fabsf(a[row * PITCH + col]);
          block_scale = fmaxf(block_scale, magnitude);
          if (row != col) block_off = fmaxf(block_off, magnitude);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          block_off = fmaxf(block_off,
              __shfl_down_sync(0xffffffffu, block_off, delta));
          block_scale = fmaxf(block_scale,
              __shfl_down_sync(0xffffffffu, block_scale, delta));
        }
        if (lane == 0) converged = block_off <= 1.0e-4f * block_scale;
      }
      group_sync<WARPS>();
      if (converged) break;
    }
  }

  if (warp == 0) {
    float key = a[lane * PITCH + lane];
    int key_index = lane;
    #pragma unroll
    for (int width = 2; width <= N; width <<= 1) {
      #pragma unroll
      for (int stride = width >> 1; stride > 0; stride >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, key, stride);
        const int other_index = __shfl_xor_sync(
            0xffffffffu, key_index, stride);
        const bool ascending = (lane & width) == 0;
        const bool lower_lane = (lane & stride) == 0;
        const bool want_minimum = ascending == lower_lane;
        const bool take_other = want_minimum ? other < key : other > key;
        if (take_other) { key = other; key_index = other_index; }
      }
    }
    permutation[lane] = key_index;
    values[matrix_id * N + lane] = key;
  }
  group_sync<WARPS>();
  float* output = vectors + (long long)matrix_id * NN;
  for (int linear = tid; linear < NN; linear += WARPS * 32) {
    const int row = linear >> 5;
    const int col = linear & 31;
    output[linear] = q[row * PITCH + permutation[col]];
  }
}

extern "C" __global__ __launch_bounds__(32, 1)
void n32_jacobi_w1(const float* a, float* q, float* l, int b) {
  jacobi_body<1>(a, q, l, b);
}
extern "C" __global__ __launch_bounds__(64, 1)
void n32_jacobi_w2(const float* a, float* q, float* l, int b) {
  jacobi_body<2>(a, q, l, b);
}
extern "C" __global__ __launch_bounds__(128, 1)
void n32_jacobi_w4(const float* a, float* q, float* l, int b) {
  jacobi_body<4>(a, q, l, b);
}
extern "C" __global__ __launch_bounds__(256, 1)
void n32_jacobi_w8(const float* a, float* q, float* l, int b) {
  jacobi_body<8>(a, q, l, b);
}
'''


DIRECT_NAME = "n32_jacobi_direct_flags"
DIRECT_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(512, 1)
void n32_jacobi_direct_flags(
    const float* __restrict__ input,
    float* __restrict__ vectors,
    float* __restrict__ values,
    int batch) {
  constexpr int N=32, PITCH=33, NN=1024;
  const int matrix_id=blockIdx.x, tid=threadIdx.x;
  const int pair=tid>>5, lane=tid&31;
  if(matrix_id>=batch)return;
  __shared__ float a[N*PITCH],q[N*PITCH],cosine[16],sine[16];
  __shared__ volatile int ready[16];
  __shared__ int permutation[32],converged;
  const float* source=input+(long long)matrix_id*NN;
  for(int linear=tid;linear<NN;linear+=512){
    const int row=linear>>5,col=linear&31;
    a[row*PITCH+col]=source[linear];
    q[row*PITCH+col]=row==col?1.0f:0.0f;
  }
  if(tid<16)ready[tid]=0;
  __syncthreads();
  #pragma unroll
  for(int sweep=0;sweep<8;++sweep){
    #pragma unroll
    for(int round_id=0;round_id<31;++round_id){
      const int p=pair==0?round_id:(round_id+pair)%31;
      const int r=pair==0?31:(round_id-pair+31)%31;
      float c=1.0f,s=0.0f;
      if(lane==0){
        const float app=a[p*PITCH+p],arr=a[r*PITCH+r];
        const float apr=0.5f*(a[p*PITCH+r]+a[r*PITCH+p]);
        float tangent=0.0f;
        if(fabsf(apr)>1.0e-30f){
          const float tau=(arr-app)/(2.0f*apr);
          const float sign=tau>=0.0f?1.0f:-1.0f;
          tangent=sign/(fabsf(tau)+sqrtf(1.0f+tau*tau));
        }
        c=rsqrtf(1.0f+tangent*tangent);s=tangent*c;
        cosine[pair]=c;sine[pair]=s;
        __threadfence_block();
        ready[pair]=sweep*31+round_id+1;
      }
      c=__shfl_sync(0xffffffffu,c,0);
      s=__shfl_sync(0xffffffffu,s,0);

      const float qp=q[lane*PITCH+p],qr=q[lane*PITCH+r];
      q[lane*PITCH+p]=c*qp-s*qr;
      q[lane*PITCH+r]=s*qp+c*qr;

      if(lane<16){
        const int expected=sweep*31+round_id+1;
        while(ready[lane]!=expected){}
        __threadfence_block();
        const float cj=cosine[lane],sj=sine[lane];
        const int cp=lane==0?round_id:(round_id+lane)%31;
        const int cr=lane==0?31:(round_id-lane+31)%31;
        const float x00=a[p*PITCH+cp],x01=a[p*PITCH+cr];
        const float x10=a[r*PITCH+cp],x11=a[r*PITCH+cr];
        const float b00=cj*x00-sj*x01;
        const float b01=sj*x00+cj*x01;
        const float b10=cj*x10-sj*x11;
        const float b11=sj*x10+cj*x11;
        a[p*PITCH+cp]=c*b00-s*b10;
        a[p*PITCH+cr]=c*b01-s*b11;
        a[r*PITCH+cp]=s*b00+c*b10;
        a[r*PITCH+cr]=s*b01+c*b11;
      }
      __syncthreads();
    }
    if(sweep>=4){
      if(pair==0){
        float off=0.0f,scale=0.0f;
        #pragma unroll
        for(int linear=lane;linear<NN;linear+=32){
          const int row=linear>>5,col=linear&31;
          const float mag=fabsf(a[row*PITCH+col]);
          scale=fmaxf(scale,mag);if(row!=col)off=fmaxf(off,mag);
        }
        #pragma unroll
        for(int d=16;d>0;d>>=1){
          off=fmaxf(off,__shfl_down_sync(0xffffffffu,off,d));
          scale=fmaxf(scale,__shfl_down_sync(0xffffffffu,scale,d));
        }
        if(lane==0)converged=off<=1.0e-4f*scale;
      }
      __syncthreads();if(converged)break;
    }
  }
  if(tid<32){
    float key=a[tid*PITCH+tid];int index=tid;
    #pragma unroll
    for(int width=2;width<=32;width<<=1){
      #pragma unroll
      for(int stride=width>>1;stride>0;stride>>=1){
        const float other=__shfl_xor_sync(0xffffffffu,key,stride);
        const int oi=__shfl_xor_sync(0xffffffffu,index,stride);
        const bool asc=(tid&width)==0,lower=(tid&stride)==0;
        const bool take=(asc==lower)?other<key:other>key;
        if(take){key=other;index=oi;}
      }
    }
    permutation[tid]=index;values[matrix_id*N+tid]=key;
  }
  __syncthreads();
  float* output=vectors+(long long)matrix_id*NN;
  for(int linear=tid;linear<NN;linear+=512){
    const int row=linear>>5,col=linear&31;
    output[linear]=q[row*PITCH+permutation[col]];
  }
}
'''


DOUBLE_NAME="n32_jacobi_double_buffer"
DOUBLE_SOURCE=r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(512,1)
void n32_jacobi_double_buffer(
    const float* __restrict__ input,float* __restrict__ vectors,
    float* __restrict__ values,int batch){
  constexpr int N=32,PITCH=33,NN=1024;
  const int matrix_id=blockIdx.x,tid=threadIdx.x;
  const int warp=tid>>5,lane=tid&31;
  if(matrix_id>=batch)return;
  __shared__ float a0[N*PITCH],a1[N*PITCH],q[N*PITCH];
  __shared__ int permutation[N],converged;
  const float* source=input+(long long)matrix_id*NN;
  for(int linear=tid;linear<NN;linear+=512){
    const int row=linear>>5,col=linear&31;
    a0[row*PITCH+col]=source[linear];
    q[row*PITCH+col]=row==col?1.0f:0.0f;
  }
  __syncthreads();
  float* current=a0;float* next=a1;
  #pragma unroll
  for(int sweep=0;sweep<8;++sweep){
    #pragma unroll
    for(int round_id=0;round_id<31;++round_id){
      float c_lane=1.0f,s_lane=0.0f;
      if(lane<16){
        const int ap=lane==0?round_id:(round_id+lane)%31;
        const int ar=lane==0?31:(round_id-lane+31)%31;
        const float app=current[ap*PITCH+ap];
        const float arr=current[ar*PITCH+ar];
        const float apr=0.5f*(current[ap*PITCH+ar]+current[ar*PITCH+ap]);
        float tangent=0.0f;
        if(fabsf(apr)>1.0e-30f){
          const float tau=(arr-app)/(2.0f*apr);
          const float sign=tau>=0.0f?1.0f:-1.0f;
          tangent=sign/(fabsf(tau)+sqrtf(1.0f+tau*tau));
        }
        c_lane=rsqrtf(1.0f+tangent*tangent);
        s_lane=tangent*c_lane;
      }
      const float ci=__shfl_sync(0xffffffffu,c_lane,warp);
      const float si=__shfl_sync(0xffffffffu,s_lane,warp);
      const int rp=warp==0?round_id:(round_id+warp)%31;
      const int rr=warp==0?31:(round_id-warp+31)%31;

      int column_pair;
      if(lane==31||lane==round_id)column_pair=0;
      else{
        const int delta=(lane-round_id+31)%31;
        column_pair=delta<=15?delta:31-delta;
      }
      const int cp=column_pair==0?round_id:(round_id+column_pair)%31;
      const int cr=column_pair==0?31:(round_id-column_pair+31)%31;
      const float cj=__shfl_sync(0xffffffffu,c_lane,column_pair);
      const float sj=__shfl_sync(0xffffffffu,s_lane,column_pair);
      const float x00=current[rp*PITCH+cp];
      const float x01=current[rp*PITCH+cr];
      const float x10=current[rr*PITCH+cp];
      const float x11=current[rr*PITCH+cr];
      float bp,br;
      if(lane==cp){
        bp=cj*x00-sj*x01;
        br=cj*x10-sj*x11;
      }else{
        bp=sj*x00+cj*x01;
        br=sj*x10+cj*x11;
      }
      next[rp*PITCH+lane]=ci*bp-si*br;
      next[rr*PITCH+lane]=si*bp+ci*br;

      const float qp=q[lane*PITCH+rp],qr=q[lane*PITCH+rr];
      q[lane*PITCH+rp]=ci*qp-si*qr;
      q[lane*PITCH+rr]=si*qp+ci*qr;
      __syncthreads();
      float* swap=current;current=next;next=swap;
    }
    if(sweep>=4){
      if(warp==0){
        float off=0.0f,scale=0.0f;
        #pragma unroll
        for(int linear=lane;linear<NN;linear+=32){
          const int row=linear>>5,col=linear&31;
          const float mag=fabsf(current[row*PITCH+col]);
          scale=fmaxf(scale,mag);if(row!=col)off=fmaxf(off,mag);
        }
        #pragma unroll
        for(int d=16;d>0;d>>=1){
          off=fmaxf(off,__shfl_down_sync(0xffffffffu,off,d));
          scale=fmaxf(scale,__shfl_down_sync(0xffffffffu,scale,d));
        }
        if(lane==0)converged=off<=1.0e-4f*scale;
      }
      __syncthreads();if(converged)break;
    }
  }
  if(tid<32){
    float key=current[tid*PITCH+tid];int index=tid;
    #pragma unroll
    for(int width=2;width<=32;width<<=1){
      #pragma unroll
      for(int stride=width>>1;stride>0;stride>>=1){
        const float other=__shfl_xor_sync(0xffffffffu,key,stride);
        const int oi=__shfl_xor_sync(0xffffffffu,index,stride);
        const bool asc=(tid&width)==0,lower=(tid&stride)==0;
        const bool take=(asc==lower)?other<key:other>key;
        if(take){key=other;index=oi;}
      }
    }
    permutation[tid]=index;values[matrix_id*N+tid]=key;
  }
  __syncthreads();
  float* output=vectors+(long long)matrix_id*NN;
  for(int linear=tid;linear<NN;linear+=512){
    const int row=linear>>5,col=linear&31;
    output[linear]=q[row*PITCH+permutation[col]];
  }
}
'''


RESIDUAL_NAME="n32_jacobi_residual_gate"
RESIDUAL_SOURCE=(sub._N32_WARP_PAIR_SOURCE
    .replace("n32_warp_pair_jacobi",RESIDUAL_NAME)
    .replace(
        "  __shared__ int permutation[N];\n  __shared__ int converged;",
        "  __shared__ int permutation[N];\n"
        "  __shared__ int converged;\n"
        "  __shared__ float residual_columns[N];\n"
        "  __shared__ float scale_columns[N];",
    ))
_res_begin=RESIDUAL_SOURCE.index("    if (sweep >= 4) {")
_res_end=RESIDUAL_SOURCE.index("  }\n\n  if (tid < N) {",_res_begin)
_residual_check=r'''    if (sweep >= 4) {
      #pragma unroll
      for (int item = 0; item < 2; ++item) {
        const int column = pair + item * 16;
        float product = 0.0f;
        #pragma unroll
        for (int k = 0; k < N; ++k)
          product = fmaf(
              source[lane * N + k], q[k * PITCH + column], product);
        const float lambda = a[column * PITCH + column];
        float residual = fabsf(
            product - q[lane * PITCH + column] * lambda);
        float scale = fabsf(source[lane * N + column]);
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          residual += __shfl_down_sync(0xffffffffu, residual, delta);
          scale += __shfl_down_sync(0xffffffffu, scale, delta);
        }
        if (lane == 0) {
          residual_columns[column] = residual;
          scale_columns[column] = scale;
        }
      }
      __syncthreads();
      if (pair == 0) {
        float residual = residual_columns[lane];
        float scale = scale_columns[lane];
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          residual = fmaxf(
              residual,
              __shfl_down_sync(0xffffffffu, residual, delta));
          scale = fmaxf(
              scale,
              __shfl_down_sync(0xffffffffu, scale, delta));
        }
        if (lane == 0) {
          // 90% of the official 200*n*eps eigen-equation gate leaves room
          // for the checker's FP64 accumulation and similarity roundoff.
          converged = residual <= 6.866455078125e-4f * scale;
        }
      }
      __syncthreads();
      if (converged) break;
    }
'''
RESIDUAL_SOURCE=(RESIDUAL_SOURCE[:_res_begin]+_residual_check+
                 RESIDUAL_SOURCE[_res_end:])


TC_NAME="n32_jacobi_tc_residual_gate"
TC_SOURCE=(sub._N32_WARP_PAIR_SOURCE
    .replace("n32_warp_pair_jacobi",TC_NAME)
    .replace(
        "extern \"C\" __global__ __launch_bounds__(512, 1)",
        "#include <mma.h>\nnamespace wmma=nvcuda::wmma;\n"
        "extern \"C\" __global__ __launch_bounds__(512, 1)",
        1,
    ).replace(
        "  __shared__ int permutation[N];\n  __shared__ int converged;",
        "  __shared__ int permutation[N];\n"
        "  __shared__ int converged;\n"
        "  __shared__ __align__(32) float gate_q[NN];\n"
        "  __shared__ __align__(32) float gate_off[NN];\n"
        "  __shared__ __align__(32) float gate_residual[NN];",
    ))
_tc_begin=TC_SOURCE.index("    if (sweep >= 4) {")
_tc_end=TC_SOURCE.index("  }\n\n  if (tid < N) {",_tc_begin)
_tc_check=r'''    if (sweep >= 4) {
      #pragma unroll
      for (int index = tid; index < NN; index += 512) {
        const int row = index >> 5;
        const int col = index & 31;
        gate_q[index] = wmma::__float_to_tf32(q[row * PITCH + col]);
        gate_off[index] = wmma::__float_to_tf32(
            row == col ? 0.0f : a[row * PITCH + col]);
      }
      __syncthreads();
      if (pair < 4) {
        const int row_tile = pair >> 1;
        const int col_tile = pair & 1;
        wmma::fragment<wmma::accumulator,16,16,8,float> acc;
        wmma::fill_fragment(acc,0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < N; k0 += 8) {
          wmma::fragment<wmma::matrix_a,16,16,8,
                         wmma::precision::tf32,wmma::row_major> left;
          wmma::fragment<wmma::matrix_b,16,16,8,
                         wmma::precision::tf32,wmma::row_major> right;
          wmma::load_matrix_sync(
              left,gate_q+row_tile*16*N+k0,N);
          wmma::load_matrix_sync(
              right,gate_off+k0*N+col_tile*16,N);
          wmma::mma_sync(acc,left,right,acc);
        }
        wmma::store_matrix_sync(
            gate_residual+row_tile*16*N+col_tile*16,
            acc,N,wmma::mem_row_major);
      }
      __syncthreads();
      if (pair == 0) {
        float residual = 0.0f;
        float scale = 0.0f;
        #pragma unroll
        for (int row = 0; row < N; ++row) {
          residual += fabsf(gate_residual[row*N+lane]);
          scale += fabsf(source[row*N+lane]);
        }
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          residual = fmaxf(
              residual,
              __shfl_down_sync(0xffffffffu,residual,delta));
          scale = fmaxf(
              scale,
              __shfl_down_sync(0xffffffffu,scale,delta));
        }
        if (lane == 0)
          converged = residual <= 6.4849853515625e-4f * scale;
      }
      __syncthreads();
      if (converged) break;
    }
'''
TC_SOURCE=TC_SOURCE[:_tc_begin]+_tc_check+TC_SOURCE[_tc_end:]


TOP8_NAME="n32_jacobi_top8_residual_gate"
TOP8_SOURCE=(sub._N32_WARP_PAIR_SOURCE
    .replace("n32_warp_pair_jacobi",TOP8_NAME)
    .replace(
        "  __shared__ int permutation[N];\n  __shared__ int converged;",
        "  __shared__ int permutation[N];\n"
        "  __shared__ int converged;\n"
        "  __shared__ int selected_columns[8];\n"
        "  __shared__ float exact_residuals[8];\n"
        "  __shared__ float gate_scale;\n"
        "  __shared__ float gate_q_norm;\n"
        "  __shared__ float remaining_off;",
    ))
_top_begin=TOP8_SOURCE.index("    if (sweep >= 4) {")
_top_end=TOP8_SOURCE.index("  }\n\n  if (tid < N) {",_top_begin)
_top_check=r'''    if (sweep >= 4) {
      if (pair == 0) {
        float off = 0.0f;
        float q_norm = 0.0f;
        float scale = 0.0f;
        #pragma unroll
        for (int row = 0; row < N; ++row) {
          if (row != lane) off += fabsf(a[row * PITCH + lane]);
          q_norm += fabsf(q[row * PITCH + lane]);
          scale += fabsf(source[row * N + lane]);
        }
        float maximum_q = q_norm;
        float maximum_scale = scale;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1) {
          maximum_q = fmaxf(
              maximum_q,
              __shfl_down_sync(0xffffffffu,maximum_q,delta));
          maximum_scale = fmaxf(
              maximum_scale,
              __shfl_down_sync(0xffffffffu,maximum_scale,delta));
        }
        int column = lane;
        #pragma unroll
        for (int width = 2; width <= N; width <<= 1) {
          #pragma unroll
          for (int stride = width >> 1; stride > 0; stride >>= 1) {
            const float other = __shfl_xor_sync(
                0xffffffffu,off,stride);
            const int other_column = __shfl_xor_sync(
                0xffffffffu,column,stride);
            const bool ascending = (lane & width) == 0;
            const bool lower_lane = (lane & stride) == 0;
            const bool want_minimum = ascending == lower_lane;
            const bool take = want_minimum ? other < off : other > off;
            if (take) { off = other; column = other_column; }
          }
        }
        const int selected = __shfl_sync(
            0xffffffffu,column,31-(lane&7));
        const float ninth = __shfl_sync(0xffffffffu,off,23);
        if (lane < 8) selected_columns[lane] = selected;
        if (lane == 0) {
          gate_q_norm = maximum_q;
          gate_scale = maximum_scale;
          remaining_off = ninth;
        }
      }
      __syncthreads();
      if (pair < 8) {
        const int column = selected_columns[pair];
        float product = 0.0f;
        #pragma unroll
        for (int k = 0; k < N; ++k)
          product = fmaf(
              source[lane*N+k],q[k*PITCH+column],product);
        const float lambda = a[column*PITCH+column];
        float residual = fabsf(
            product-q[lane*PITCH+column]*lambda);
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
          residual += __shfl_down_sync(
              0xffffffffu,residual,delta);
        if (lane == 0) exact_residuals[pair] = residual;
      }
      __syncthreads();
      if (pair == 0) {
        float residual = lane < 8 ? exact_residuals[lane] : 0.0f;
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
          residual = fmaxf(
              residual,
              __shfl_down_sync(0xffffffffu,residual,delta));
        if (lane == 0) {
          const float allowed = 6.4849853515625e-4f * gate_scale;
          converged = residual <= allowed
              && gate_q_norm * remaining_off <= allowed;
        }
      }
      __syncthreads();
      if (converged) break;
    }
'''
TOP8_SOURCE=TOP8_SOURCE[:_top_begin]+_top_check+TOP8_SOURCE[_top_end:]


def make(warps: int):
    name=f"n32_jacobi_w{warps}"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE,name),name)


def make_direct():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(DIRECT_SOURCE,DIRECT_NAME),DIRECT_NAME
    )


def make_double():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(DOUBLE_SOURCE,DOUBLE_NAME),DOUBLE_NAME
    )


def make_residual():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(RESIDUAL_SOURCE,RESIDUAL_NAME),RESIDUAL_NAME
    )


def make_tc():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(TC_SOURCE,TC_NAME),TC_NAME
    )


def make_top8():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(TOP8_SOURCE,TOP8_NAME),TOP8_NAME
    )


def triangular_source():
    pairs=[(i,j) for i in range(16) for j in range(i,16)]
    ti=",".join(str(i) for i,_ in pairs)
    tj=",".join(str(j) for _,j in pairs)
    src=DIRECT_SOURCE.replace(DIRECT_NAME,"n32_jacobi_direct_triangular")
    src=src.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n"
        f"__device__ __constant__ unsigned char TRI_I[136]={{{ti}}};\n"
        f"__device__ __constant__ unsigned char TRI_J[136]={{{tj}}};",
        1,
    ).replace(
        "  __shared__ volatile int ready[16];\n", ""
    ).replace(
        "  if(tid<16)ready[tid]=0;\n", ""
    ).replace(
        "        __threadfence_block();\n        ready[pair]=sweep*31+round_id+1;\n",
        "",
    )
    begin=src.index("      if(lane<16){")
    end=src.index("      __syncthreads();\n    }",begin)+len("      __syncthreads();")
    update=r'''      __syncthreads();
      if(tid<136){
        const int owner=TRI_I[tid],other=TRI_J[tid];
        const int p0=owner==0?round_id:(round_id+owner)%31;
        const int p1=owner==0?31:(round_id-owner+31)%31;
        const int c0=other==0?round_id:(round_id+other)%31;
        const int c1=other==0?31:(round_id-other+31)%31;
        const float ci=cosine[owner],si=sine[owner];
        const float cj=cosine[other],sj=sine[other];
        const float x00=a[p0*PITCH+c0],x01=a[p0*PITCH+c1];
        const float x10=a[p1*PITCH+c0],x11=a[p1*PITCH+c1];
        const float b00=cj*x00-sj*x01;
        const float b01=sj*x00+cj*x01;
        const float b10=cj*x10-sj*x11;
        const float b11=sj*x10+cj*x11;
        const float o00=ci*b00-si*b10;
        const float o01=ci*b01-si*b11;
        const float o10=si*b00+ci*b10;
        const float o11=si*b01+ci*b11;
        a[p0*PITCH+c0]=o00;a[p0*PITCH+c1]=o01;
        a[p1*PITCH+c0]=o10;a[p1*PITCH+c1]=o11;
        if(owner!=other){
          a[c0*PITCH+p0]=o00;a[c0*PITCH+p1]=o10;
          a[c1*PITCH+p0]=o01;a[c1*PITCH+p1]=o11;
        }
      }
      __syncthreads();'''
    return src[:begin]+update+src[end:]


def make_triangular():
    name="n32_jacobi_direct_triangular"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(triangular_source(),name),name
    )


@torch.no_grad()
def solve(kernel, warps, x):
    q=torch.empty_like(x);l=torch.empty(x.shape[:-1],device=x.device)
    kernel.launch((x.shape[0],1,1),(warps*32,1,1),(x,q,l,x.shape[0]))
    return q,l


def timing(fn,warmup=10,repeat=100):
    for _ in range(warmup):fn()
    torch.cuda.synchronize();ts=[]
    for _ in range(repeat):
        a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();fn();b.record();torch.cuda.synchronize();ts.append(a.elapsed_time(b))
    return ts


def main():
    p=argparse.ArgumentParser();p.add_argument("--warps",type=int,choices=(1,2,4,8),nargs="+",default=(1,2,4,8));p.add_argument("--direct",action="store_true");p.add_argument("--triangular",action="store_true");p.add_argument("--double",action="store_true");p.add_argument("--residual",action="store_true");p.add_argument("--tc",action="store_true");p.add_argument("--top8",action="store_true");args=p.parse_args()
    x=generate_input(20,32,1,42,"dense")
    base=timing(lambda:sub._small_jacobi_eigh(x));print("base",statistics.median(base),min(base))
    for w in args.warps:
        k=make(w);out=solve(k,w,x);print("w",w,"check",check_implementation(x,out))
        ts=timing(lambda:solve(k,w,x));print("w",w,"median",statistics.median(ts),"min",min(ts),ts)
    if args.direct:
        k=make_direct();out=solve(k,16,x);print("direct check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("direct median",statistics.median(ts),"min",min(ts),ts)
    if args.triangular:
        k=make_triangular();out=solve(k,16,x);print("triangular check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("triangular median",statistics.median(ts),"min",min(ts),ts)
    if args.double:
        k=make_double();out=solve(k,16,x);print("double check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("double median",statistics.median(ts),"min",min(ts),ts)
    if args.residual:
        k=make_residual();out=solve(k,16,x);print("residual check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("residual median",statistics.median(ts),"min",min(ts),ts)
    if args.tc:
        k=make_tc();out=solve(k,16,x);print("tc check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("tc median",statistics.median(ts),"min",min(ts),ts)
    if args.top8:
        k=make_top8();out=solve(k,16,x);print("top8 check",check_implementation(x,out))
        ts=timing(lambda:solve(k,16,x));print("top8 median",statistics.median(ts),"min",min(ts),ts)


if __name__=="__main__":main()
