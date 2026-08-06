"""Research-only blocked-B4 replacement for the rankdef positive n96 leaf."""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "/home/zhongmingy/repos/eigh-submission")

import submission as s


N = 96
BLOCK = 4
REDUCE_NAME = "research_rankdef_reduce96_block4"
SOLVE_NAME = "research_rankdef_solve96_parallel_mgs"


def reduce_source():
    return (
        s._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=96,TRI=N*(N+1)/2,B=4;",
        )
        .replace(s._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(256,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<8?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=8,ROWS=32;")
    )


def solve_source():
    base = s._N96_PACKED_TILED_SOURCE
    prefix = base[: base.index('extern "C" __global__')]
    tail = base[base.index("  // Parallel Sturm bisection followed") :]
    wy = tail.index("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
    tail = tail[:wy] + '''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    header = f'''extern "C" __global__ __launch_bounds__(256,4)
void {SOLVE_NAME}(const float* __restrict__ diagonal_input,
 const float* __restrict__ off_diagonal_input,float* __restrict__ output_q,
 float* __restrict__ output_l,unsigned long long* __restrict__ timers) {{
  constexpr int rank=0; const int matrix_id=blockIdx.x;
  const int tid=threadIdx.x; constexpr int first_row=0;
  extern __shared__ __align__(16) unsigned char storage[];
  float* q=reinterpret_cast<float*>(storage);
  float* v=q+N*N; float* w=v+N; float* partial=w+N;
  float* rotation_c=partial+N; float* rotation_s=rotation_c+N;
  float* sort_values=rotation_s+N;
  int* sort_indices=reinterpret_cast<int*>(sort_values+SORT_N);
  float* scratch=reinterpret_cast<float*>(sort_indices+SORT_N);
  float* diagonal=scratch+256; float* off_diagonal=diagonal+N;
  int* control=reinterpret_cast<int*>(off_diagonal+N);
  float* a0=q; float* v0=v; float* w0=w; float* partial0=partial;
  float* rotation_c0=rotation_c; float* rotation_s0=rotation_s;
  float* diagonal0=diagonal; float* off_diagonal0=off_diagonal;
  int* control0=control;
  if(tid<N){{diagonal[tid]=diagonal_input[matrix_id*N+tid];
             off_diagonal[tid]=off_diagonal_input[matrix_id*N+tid];}}
  __syncthreads();
  if(tid==0){{unsigned long long now=clock64();timers[matrix_id*5]=now;timers[matrix_id*5+1]=now;}}
'''
    source = (prefix + header + tail).replace("step < 27", "step < 18")
    old = '''  // Independent inverse iterations only lose visible orthogonality for very
  // tight adjacent pairs.  A local ordered MGS pass repairs those pairs while
  // rotating by an amount far below the checker tolerance for their gap.
  float* partial1 = partial;
  for (int eigen_column = 1; eigen_column < N; ++eigen_column) {
    const float gap = output_l[matrix_id * N + eigen_column] -
        output_l[matrix_id * N + eigen_column - 1];
    if (gap < 5.0e-3f) {
      if (tid == 0) {
        float dot = 0.0f;
        for (int local_row = 0; local_row < HALF; ++local_row)
          dot += q[local_row * N + eigen_column - 1] *
              q[local_row * N + eigen_column];
        partial[0] = dot;
      }
      __syncthreads();
      const float dot = partial[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (tid < HALF)
        q[tid * N + eigen_column] =
            (q[tid * N + eigen_column] -
             dot * q[tid * N + eigen_column - 1]) * inverse_norm;
      __syncthreads();
    }
  }
'''
    new = '''  // Two-color adjacent repair: eight independent pairs per wave.
  const int local_warp=tid>>5,local_lane=tid&31;
  #pragma unroll
  for(int parity=0;parity<2;++parity){
    for(int eigen_column=1+parity+2*local_warp;
        eigen_column<N;eigen_column+=16){
      const float gap=output_l[matrix_id*N+eigen_column]-
          output_l[matrix_id*N+eigen_column-1];
      if(gap<5.0e-3f){
        float dot=0.f;
        for(int row=local_lane;row<N;row+=32)
          dot+=q[row*N+eigen_column-1]*q[row*N+eigen_column];
        #pragma unroll
        for(int offset=16;offset>0;offset>>=1)
          dot+=__shfl_down_sync(0xffffffff,dot,offset);
        dot=__shfl_sync(0xffffffff,dot,0);
        const float inverse_norm=rsqrtf(fmaxf(1.f-dot*dot,1.0e-12f));
        for(int row=local_lane;row<N;row+=32)
          q[row*N+eigen_column]=(q[row*N+eigen_column]-
              dot*q[row*N+eigen_column-1])*inverse_norm;
      }
    }
    __syncthreads();
  }
'''
    if source.count(old) != 1:
        raise RuntimeError("n96 MGS template changed")
    return source.replace(old, new)


def kernels():
    reduction = s.CUDAKernel(
        s._fast_nvrtc_compile(reduce_source(), REDUCE_NAME), REDUCE_NAME
    )
    solve = s.CUDAKernel(
        s._fast_nvrtc_compile(solve_source(), SOLVE_NAME), SOLVE_NAME
    )
    return reduction, solve


REDUCE_SHARED = (N * (N + 1) // 2 + 2 * BLOCK * N + N + 32 + 2 * BLOCK) * 4


@torch.no_grad()
def blocked_n96(data: torch.Tensor, reduction, solve):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty((batch, N), device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reduction.launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=REDUCE_SHARED,
    )
    solve.launch(
        (batch, 1, 1),
        (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, timers),
        shared_mem=s._N96_SHARED_BYTES,
    )
    return s._tensor_wy_backtransform_saved_(vectors, saved), values

