"""Research-only n176 E185 performance work (GPU3).

No symbol in submission.py is mutated at import time.  Candidate kernels and
the guarded drop-in path live here so root integration can remain deliberate.
"""

from __future__ import annotations

import functools
import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input


_PERSISTENT_REPLAY_NAME = "tmp_gpu3_n176_persistent_replay32"
_PERSISTENT_REPLAY_SOURCE = r'''
#include <cuda_runtime.h>

static __device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int delta=16;delta;delta>>=1)
    value += __shfl_down_sync(0xffffffffu,value,delta);
  return value;
}

extern "C" __global__ __launch_bounds__(1024,1)
void tmp_gpu3_n176_persistent_replay32(
    float* __restrict__ vectors,
    const float* __restrict__ saved) {
  constexpr int N=176,COLS=32,CTAS=(N+COLS-1)/COLS;
  const int matrix=blockIdx.x/CTAS;
  const int tile=blockIdx.x-matrix*CTAS;
  const int warp=threadIdx.x>>5,lane=threadIdx.x&31;
  const int column=tile*COLS+warp;
  const long long base=(long long)matrix*N*N;
  float q0=0.f,q1=0.f,q2=0.f,q3=0.f,q4=0.f,q5=0.f;
  if(column<N){
    int r=lane;
    if(r<N)q0=vectors[base+(long long)r*N+column];r+=32;
    if(r<N)q1=vectors[base+(long long)r*N+column];r+=32;
    if(r<N)q2=vectors[base+(long long)r*N+column];r+=32;
    if(r<N)q3=vectors[base+(long long)r*N+column];r+=32;
    if(r<N)q4=vectors[base+(long long)r*N+column];r+=32;
    if(r<N)q5=vectors[base+(long long)r*N+column];
  }
  #pragma unroll 1
  for(int reflector=N-3;reflector>=0;--reflector){
    const float* v=saved+base+(long long)reflector*N;
    float dot=0.f;
    int r=lane;
    if(r>reflector&&r<N)dot=fmaf(v[r],q0,dot);r+=32;
    if(r>reflector&&r<N)dot=fmaf(v[r],q1,dot);r+=32;
    if(r>reflector&&r<N)dot=fmaf(v[r],q2,dot);r+=32;
    if(r>reflector&&r<N)dot=fmaf(v[r],q3,dot);r+=32;
    if(r>reflector&&r<N)dot=fmaf(v[r],q4,dot);r+=32;
    if(r>reflector&&r<N)dot=fmaf(v[r],q5,dot);
    dot=__shfl_sync(0xffffffffu,warp_sum(dot),0);
    r=lane;
    if(r>reflector&&r<N)q0=fmaf(-2.f*v[r],dot,q0);r+=32;
    if(r>reflector&&r<N)q1=fmaf(-2.f*v[r],dot,q1);r+=32;
    if(r>reflector&&r<N)q2=fmaf(-2.f*v[r],dot,q2);r+=32;
    if(r>reflector&&r<N)q3=fmaf(-2.f*v[r],dot,q3);r+=32;
    if(r>reflector&&r<N)q4=fmaf(-2.f*v[r],dot,q4);r+=32;
    if(r>reflector&&r<N)q5=fmaf(-2.f*v[r],dot,q5);
  }
  if(column<N){
    int r=lane;
    if(r<N)vectors[base+(long long)r*N+column]=q0;r+=32;
    if(r<N)vectors[base+(long long)r*N+column]=q1;r+=32;
    if(r<N)vectors[base+(long long)r*N+column]=q2;r+=32;
    if(r<N)vectors[base+(long long)r*N+column]=q3;r+=32;
    if(r<N)vectors[base+(long long)r*N+column]=q4;r+=32;
    if(r<N)vectors[base+(long long)r*N+column]=q5;
  }
}
'''


@functools.lru_cache(maxsize=None)
def persistent_replay_kernel(columns: int = 32):
    name = f"tmp_gpu3_n176_persistent_replay{columns}"
    source = (
        _PERSISTENT_REPLAY_SOURCE
        .replace(_PERSISTENT_REPLAY_NAME, name)
        .replace("constexpr int N=176,COLS=32,CTAS=(N+COLS-1)/COLS;",
                 f"constexpr int N=176,COLS={columns},CTAS=(N+COLS-1)/COLS;")
        .replace("__launch_bounds__(1024,1)",
                 f"__launch_bounds__({columns * 32},1)")
    )
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, name), name,
    )


@torch.no_grad()
def persistent_replay(
    vectors: torch.Tensor, saved: torch.Tensor, *, columns: int = 32
):
    ctas = (176 + columns - 1) // columns
    persistent_replay_kernel(columns).launch(
        (vectors.shape[0] * ctas, 1, 1),
        (columns * 32, 1, 1),
        (vectors, saved),
    )
    return vectors


@torch.no_grad()
def tensor_replay_precomputed(
    vectors: torch.Tensor, saved: torch.Tensor, triangular: torch.Tensor
):
    batch, n, _ = vectors.shape
    panel_total = 6
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * 32
        panel_count = min(32, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (batch, triton.cdiv(n, 64))
        ](
            vectors, saved, triangular, n, active_start, panel_rows,
            n * n, panel_start * n + active_start, n, panel_count,
            0, panel_total * 32 * 32, panel_id * 32 * 32,
            panel_width=32, masked_support=True, projection_stages=1,
            block_rows=32, block_cols=64, num_warps=4, num_stages=1,
        )
    return vectors


def timed(fn, warmup=5, repeats=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    result = None
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); result = fn(); end.record()
        torch.cuda.synchronize()
        samples.append(begin.elapsed_time(end))
    return result, samples


@functools.lru_cache(maxsize=None)
def reduce_kernel(update_pairs: int = 16, threads: int = 768):
    if update_pairs == 16 and threads == 768:
        return sub._e185_reduce176_block4_kernel()
    rows = threads // update_pairs
    if rows * update_pairs != threads or threads % 32:
        raise ValueError((update_pairs, threads))
    warps = threads // 32
    name = f"tmp_gpu3_reduce176_b4_p{update_pairs}_t{threads}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
    source = source.replace("__launch_bounds__(768,1)",
                            f"__launch_bounds__({threads},1)")
    source = source.replace("constexpr int PAIRS=16,ROWS=48;",
                            f"constexpr int PAIRS={update_pairs},ROWS={rows};")
    # The reflector norm/projection reductions consume one scalar per warp.
    source = source.replace("total=tid<24?scratch[tid]:0.f;",
                            f"total=tid<{warps}?scratch[tid]:0.f;")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=None)
def dense_wmma_reduce_kernel(tf32x3: bool = True, panel: int = 8):
    """Dense shared triangle with WMMA rank-2B trailing updates."""
    name = f"tmp_gpu3_reduce176_b{panel}_dense_wmma" + ("_x3" if tf32x3 else "_x1")
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    source = source.replace("#include <cuda_runtime.h>", '''#include <cuda_runtime.h>
#include <mma.h>
namespace wmma=nvcuda::wmma;''', 1)
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
    source = source.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        f"constexpr int N=176,TRI=N*N,B={panel};",
    )
    source = source.replace(
        ''' for(int row=0;row<N;++row)if(tid<=row)
   a[row*(row+1)/2+tid]=src[row*N+tid];''',
        ''' for(int index=tid;index<N*N;index+=blockDim.x){
   int row=index/N,col=index-row*N;
   a[index]=row>=col?src[index]:0.f;
 }''',
    )
    replacements = {
        "a[row*(row+1)/2+col]": "a[row*N+col]",
        "a[col*(col+1)/2+col]": "a[col*N+col]",
        "a[rr*(rr+1)/2+cc]": "a[rr*N+cc]",
        "a[gr*(gr+1)/2+gc]": "a[gr*N+gc]",
        "a[(N-1)*N/2+N-2]": "a[(N-1)*N+N-2]",
        "a[(N-2)*(N-1)/2+N-2]": "a[(N-2)*N+N-2]",
        "a[(N-1)*N/2+N-1]": "a[(N-1)*N+N-1]",
    }
    for old, new in replacements.items():
        source = source.replace(old, new)
    old_update = '''  int begin=panel+count,length=N-begin;
  constexpr int PAIRS=16,ROWS=48;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i){
     int gr=begin+i,gc=begin+j;
     float value=a[gr*N+gc];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
     a[gr*N+gc]=value;
     if(j+1<length&&j+1<=i){
      ++gc;
      value=a[gr*N+gc];
      #pragma unroll
      for(int h=0;h<B;++h)if(h<count)
        value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
      a[gr*N+gc]=value;
     }
    }
   }
  __syncthreads();'''
    x3_fragments = '''
      wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,
                     wmma::row_major> al;
      wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,
                     wmma::col_major> bl;''' if tf32x3 else ""
    x3_fill_a = '''
        al.x[item]=-wmma::__float_to_tf32(value-high);''' if tf32x3 else ""
    x3_fill_b = '''
        bl.x[item]=wmma::__float_to_tf32(value-high);''' if tf32x3 else ""
    x3_mma = '''
      wmma::mma_sync(acc,al,b,acc);
      wmma::mma_sync(acc,aa,bl,acc);''' if tf32x3 else ""
    new_update = f'''  int begin=panel+count,length=N-begin;
  float*stage_a=coeff_b+B,*stage_b=stage_a+N*(2*B);
  for(int index=tid;index<N*(2*B);index+=blockDim.x){{
   int row=index/(2*B),k=index-row*(2*B);
   stage_a[index]=k<B?V[k*N+row]:W[(k-B)*N+row];
   stage_b[index]=k<B?W[k*N+row]:V[(k-B)*N+row];
  }}
  __syncthreads();
  int full=length/16,warp_tile=warp;
  for(int tile=warp_tile;tile<full*full;tile+=blockDim.x/32){{
   int tr=tile/full,tc=tile-tr*full;
   if(tr>=tc){{
    int gr=begin+16*tr,gc=begin+16*tc;
    wmma::fragment<wmma::accumulator,16,16,8,float>acc;
    wmma::load_matrix_sync(acc,a+gr*N+gc,N,wmma::mem_row_major);
    #pragma unroll
    for(int k0=0;k0<2*B;k0+=8){{
      wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,
                     wmma::row_major>aa;
      wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,
                     wmma::col_major>b;{x3_fragments}
      wmma::load_matrix_sync(aa,stage_a+gr*(2*B)+k0,2*B);
      wmma::load_matrix_sync(b,stage_b+gc*(2*B)+k0,2*B);
      #pragma unroll
      for(int item=0;item<aa.num_elements;++item){{
        float value=aa.x[item],high=wmma::__float_to_tf32(value);
        aa.x[item]=-high;{x3_fill_a}
      }}
      #pragma unroll
      for(int item=0;item<b.num_elements;++item){{
        float value=b.x[item],high=wmma::__float_to_tf32(value);
        b.x[item]=high;{x3_fill_b}
      }}
      wmma::mma_sync(acc,aa,b,acc);{x3_mma}
    }}
    wmma::store_matrix_sync(a+gr*N+gc,acc,N,wmma::mem_row_major);
   }}
  }}
  __syncthreads();
  int limit=full*16;
  constexpr int PAIRS=16,ROWS=48;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){{
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i&&(i>=limit||j>=limit)){{
     int gr=begin+i,gc=begin+j;
     float value=a[gr*N+gc];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
     a[gr*N+gc]=value;
     if(j+1<length&&j+1<=i&&(i>=limit||j+1>=limit)){{
      ++gc;value=a[gr*N+gc];
      #pragma unroll
      for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
      a[gr*N+gc]=value;
     }}
    }}
   }}
  __syncthreads();'''
    if source.count(old_update) != 1:
        raise RuntimeError("dense WMMA update template mismatch")
    source = source.replace(old_update, new_update, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=1)
def skip_update_reduce_kernel():
    """Profiling lower bound: retain reflector work, omit panel rank updates."""
    name = "tmp_gpu3_reduce176_skip_update"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        sub._E185_N176_BLOCK4_REDUCE_NAME, name
    )
    start = source.index("  int begin=panel+count,length=N-begin;")
    end = source.index("  __syncthreads();\n }", start) + len("  __syncthreads();")
    source = source[:start] + "  __syncthreads();" + source[end:]
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=None)
def packed_wmma_reduce_kernel(tf32x3: bool = True):
    """Keep the fast packed reflector path; tensorize only rank-8 updates."""
    name = "tmp_gpu3_reduce176_b4_packed_wmma" + ("_x3" if tf32x3 else "_x1")
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        "#include <cuda_runtime.h>", '''#include <cuda_runtime.h>
#include <mma.h>
namespace wmma=nvcuda::wmma;''', 1
    ).replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
    old = '''  int begin=panel+count,length=N-begin;
  constexpr int PAIRS=16,ROWS=48;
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
    frag_decl = '''
    wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,
                   wmma::row_major>al;
    wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,
                   wmma::col_major>bl;''' if tf32x3 else ""
    fill_al = '''
      al.x[item]=-wmma::__float_to_tf32(value-high);''' if tf32x3 else ""
    fill_bl = '''
      bl.x[item]=wmma::__float_to_tf32(value-high);''' if tf32x3 else ""
    mma_extra = '''
    wmma::mma_sync(acc,al,b,acc);
    wmma::mma_sync(acc,aa,bl,acc);''' if tf32x3 else ""
    new = f'''  int begin=panel+count,length=N-begin;
  float*stage_a=coeff_b+B,*stage_b=stage_a+N*(2*B);
  float*warp_tiles=stage_b+N*(2*B);
  for(int index=tid;index<N*(2*B);index+=blockDim.x){{
   int row=index/(2*B),k=index-row*(2*B);
   stage_a[index]=k<B?V[k*N+row]:W[(k-B)*N+row];
   stage_b[index]=k<B?W[k*N+row]:V[(k-B)*N+row];
  }}
  __syncthreads();
  int full=length/16;
  float*tile_buffer=warp_tiles+warp*16*16;
  for(int tile=warp;tile<full*full;tile+=blockDim.x/32){{
   int tr=tile/full,tc=tile-tr*full;
   if(tr>=tc){{
    int gr=begin+16*tr,gc=begin+16*tc;
    for(int item=lane;item<256;item+=32){{
     int r=item>>4,c=item&15;
     tile_buffer[item]=(gr+r>=gc+c)
       ?a[(gr+r)*(gr+r+1)/2+gc+c]:0.f;
    }}
    __syncwarp();
    wmma::fragment<wmma::accumulator,16,16,8,float>acc;
    wmma::fragment<wmma::matrix_a,16,16,8,wmma::precision::tf32,
                   wmma::row_major>aa;
    wmma::fragment<wmma::matrix_b,16,16,8,wmma::precision::tf32,
                   wmma::col_major>b;{frag_decl}
    wmma::load_matrix_sync(acc,tile_buffer,16,wmma::mem_row_major);
    wmma::load_matrix_sync(aa,stage_a+gr*(2*B),2*B);
    wmma::load_matrix_sync(b,stage_b+gc*(2*B),2*B);
    #pragma unroll
    for(int item=0;item<aa.num_elements;++item){{
      float value=aa.x[item],high=wmma::__float_to_tf32(value);
      aa.x[item]=-high;{fill_al}
    }}
    #pragma unroll
    for(int item=0;item<b.num_elements;++item){{
      float value=b.x[item],high=wmma::__float_to_tf32(value);
      b.x[item]=high;{fill_bl}
    }}
    wmma::mma_sync(acc,aa,b,acc);{mma_extra}
    wmma::store_matrix_sync(tile_buffer,acc,16,wmma::mem_row_major);
    __syncwarp();
    for(int item=lane;item<256;item+=32){{
     int r=item>>4,c=item&15;
     if(gr+r>=gc+c)a[(gr+r)*(gr+r+1)/2+gc+c]=tile_buffer[item];
    }}
   }}
  }}
  __syncthreads();
  int limit=full*16;
  constexpr int PAIRS=16,ROWS=48;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=2*PAIRS){{
    int i=rb+tr,j=cb+2*tp;
    if(i<length&&j<length&&j<=i&&(i>=limit||j>=limit)){{
     int gr=begin+i,gc=begin+j;
     float value=a[gr*(gr+1)/2+gc];
     #pragma unroll
     for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
     a[gr*(gr+1)/2+gc]=value;
     if(j+1<length&&j+1<=i&&(i>=limit||j+1>=limit)){{
      ++gc;value=a[gr*(gr+1)/2+gc];
      #pragma unroll
      for(int h=0;h<B;++h)if(h<count)
       value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
      a[gr*(gr+1)/2+gc]=value;
     }}
    }}
   }}
  __syncthreads();'''
    if source.count(old) != 1:
        raise RuntimeError("packed WMMA template mismatch")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=None)
def vector_update_reduce_kernel(items: int):
    """Amortize each trailing-update row's V/W loads over 4 or 8 columns."""
    if 32 % items:
        raise ValueError(items)
    groups = 32 // items
    rows = 768 // groups
    name = f"tmp_gpu3_reduce176_b4_items{items}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        sub._E185_N176_BLOCK4_REDUCE_NAME, name
    )
    old = '''  constexpr int PAIRS=16,ROWS=48;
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
   }'''
    new = f'''  constexpr int GROUPS={groups},ROWS={rows},ITEMS={items};
  int tr=tid/GROUPS,tp=tid-tr*GROUPS;
  for(int rb=0;rb<length;rb+=ROWS)
   for(int cb=0;cb<rb+ROWS;cb+=ITEMS*GROUPS){{
    int i=rb+tr,j=cb+ITEMS*tp;
    if(i<length&&j<length&&j<=i){{
     int gr=begin+i;
     #pragma unroll
     for(int item=0;item<ITEMS;++item){{
      int jj=j+item;
      if(jj<length&&jj<=i){{
       int gc=begin+jj;
       float value=a[gr*(gr+1)/2+gc];
       #pragma unroll
       for(int h=0;h<B;++h)if(h<count)
        value-=V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc];
       a[gr*(gr+1)/2+gc]=value;
      }}
     }}
    }}
   }}'''
    if source.count(old) != 1:
        raise RuntimeError("vector update template mismatch")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=None)
def solve_kernel(sturm_steps: int, gap: float):
    if gap == 5.0e-3:
        return sub._e148_solve176_kernel(sturm_steps, parallel_mgs=True)
    tag = str(gap).replace(".", "p").replace("-", "m")
    name = f"tmp_gpu3_solve176_s{sturm_steps}_g{tag}"
    source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 88;")
        .replace(sub._E107_SOLVE160_NAME, name)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
        .replace("step < 24", f"step < {sturm_steps}", 1)
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    source = source.replace("gap < 5.0e-3f", f"gap < {gap:.9g}f")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.lru_cache(maxsize=None)
def matvec_group_reduce_kernel(group: int):
    if group == 4:
        return sub._e185_reduce176_block4_kernel()
    name = f"tmp_gpu3_reduce176_b4_g{group}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        sub._E185_N176_BLOCK4_REDUCE_NAME, name
    )
    old = '''   constexpr int G=4;
   int mlane=tid&(G-1),row=tid/G;
   float product=0.f;
   if(row<length){
    int gr=begin+row;
    for(int j=mlane;j<length;j+=G){
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
    }
   }
   #pragma unroll
   for(int sh=G/2;sh;sh>>=1)
     product+=__shfl_down_sync(0xffffffff,product,sh);
   float lp=0.f;
   if(mlane==0&&row<length){
    int gr=begin+row;
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
   }'''
    new = f'''   constexpr int G={group};
   int mlane=tid&(G-1);
   float lp=0.f;
   for(int row=tid/G;row<length;row+=blockDim.x/G){{
    int gr=begin+row;
    float product=0.f;
    for(int j=mlane;j<length;j+=G){{
     int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
    }}
    #pragma unroll
    for(int sh=G/2;sh;sh>>=1)
      product+=__shfl_down_sync(0xffffffff,product,sh);
    if(mlane==0){{
     #pragma unroll
     for(int h=0;h<B;++h)if(h<p)
       product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
     W[p*N+gr]=product;
     lp+=V[p*N+gr]*product;
    }}
   }}'''
    if source.count(old) != 1:
        raise RuntimeError("matvec group template mismatch")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def fast_eigh(
    data: torch.Tensor,
    *,
    sturm_steps: int = 23,
    update_pairs: int = 16,
    reduction_threads: int = 768,
    parallel_mgs: bool = True,
    mgs_gap: float = 5.0e-3,
    replay: str = "tensor",
    output_guard: torch.Tensor | None = None,
):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reduce_kernel(update_pairs, reduction_threads).launch(
        (batch, 1, 1), (reduction_threads, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    (solve_kernel(sturm_steps, mgs_gap) if parallel_mgs else
     sub._e148_solve176_kernel(sturm_steps, parallel_mgs=False)).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    if output_guard is not None:
        sub._e185_n176_output_guard_kernel().launch(
            (1, 1, 1), (32, 1, 1),
            (values, output_guard, batch),
        )
    if replay == "persistent":
        vectors = persistent_replay(vectors, saved)
    else:
        vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    return vectors, values


@torch.no_grad()
def guarded_candidate(data: torch.Tensor, **kwargs):
    safe = torch.empty((), device=data.device, dtype=torch.bool)
    output = fast_eigh(data, output_guard=safe, **kwargs)
    if bool(safe.item()):
        return output
    return sub._direct_n176_guarded_eigh(data)


def paired(data, candidate, repeats=30):
    for _ in range(5):
        sub._e185_guarded_n176_eigh(data)
        candidate(data)
    root, new = [], []
    candidate_output = None
    for index in range(repeats):
        order = (
            ((root, sub._e185_guarded_n176_eigh), (new, candidate))
            if index % 2 == 0 else
            ((new, candidate), (root, sub._e185_guarded_n176_eigh))
        )
        for samples, fn in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); output = fn(data); end.record()
            torch.cuda.synchronize()
            samples.append(begin.elapsed_time(end))
            if fn is candidate:
                candidate_output = output
    return root, new, candidate_output


def main():
    data = generate_input(40, 176, 1, 423053, "dense")
    for pairs in (8, 16, 32):
        fn = lambda pairs=pairs: guarded_candidate(data, update_pairs=pairs)
        output, samples = timed(fn, warmup=3, repeats=20)
        print("pairs", pairs, statistics.median(samples), min(samples),
              check_implementation(data, output))


if __name__ == "__main__":
    main()
