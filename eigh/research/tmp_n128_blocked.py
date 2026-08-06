from __future__ import annotations
import statistics,sys,torch
sys.path.insert(0,"/home/zhongmingy/repos/eigh-submission")
import submission as s
from reference import check_implementation,generate_input

def reduce_kernel(block:int):
 name=f"research_reduce128_block{block}"
 src=(s._E185_N176_BLOCK4_REDUCE_SOURCE
      .replace("constexpr int N=176,TRI=N*(N+1)/2,B=4;",f"constexpr int N=128,TRI=N*(N+1)/2,B={block};")
      .replace(s._E185_N176_BLOCK4_REDUCE_NAME,name)
      .replace("__launch_bounds__(768,1)","__launch_bounds__(256,1)")
      .replace("total=tid<24?scratch[tid]:0.f","total=tid<8?scratch[tid]:0.f")
      .replace("constexpr int G=4;","constexpr int G=2;")
      .replace("constexpr int PAIRS=16,ROWS=48;","constexpr int PAIRS=8,ROWS=32;"))
 # The source has B-sized shared arrays and loops, so replacing the constant is sufficient.
 return s.CUDAKernel(s._fast_nvrtc_compile(src,name),name)

def solve_source(parallel_mgs:bool):
 base=s._N128_PACKED_TILED_SOURCE
 pre=base[:base.index('extern "C" __global__')]
 tail=base[base.index("  // Parallel Sturm bisection followed"):]
 wy=tail.index("  // Apply normalized reflectors in reverse blocks of WY_BLOCK.")
 direct='''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
 tail=tail[:wy]+direct
 name="research_solve128"+("_pmgs" if parallel_mgs else "_serial")
 header=f'''extern "C" __global__ __launch_bounds__(256,2)
void {name}(const float* __restrict__ diagonal_input,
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
 src=(pre+header+tail).replace("step < 27","step < 18")
 if parallel_mgs:
  old='''  // Independent inverse iterations only lose visible orthogonality for very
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
  new='''  // Two-color adjacent repair: eight independent pairs per wave.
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
  assert src.count(old)==1
  src=src.replace(old,new)
 return name,src

def solve_kernel(parallel:bool):
 name,src=solve_source(parallel)
 return s.CUDAKernel(s._fast_nvrtc_compile(src,name),name)

def shared_reduce(block:int):return (128*129//2+2*block*128+128+32+2*block)*4
@torch.no_grad()
def candidate(x,rk,sk):
 B=x.shape[0];saved=torch.empty_like(x);d=torch.empty((B,128),device=x.device);e=torch.empty_like(d);q=torch.empty_like(x);l=torch.empty_like(d);tm=torch.empty((B,5),device=x.device,dtype=torch.int64)
 block=int(rk._func_name.rsplit("block",1)[1])
 rk.launch((B,1,1),(256,1,1),(x,saved,d,e,tm),shared_mem=shared_reduce(block))
 sk.launch((B,1,1),(256,1,1),(d,e,q,l,tm),shared_mem=s._N128_SHARED_BYTES)
 return s._tensor_wy_backtransform_saved_(q,saved),l
def bench(fn,reps=15):
 for _ in range(3):fn()
 torch.cuda.synchronize();v=[]
 for _ in range(7):
  a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record()
  for _ in range(reps):fn()
  b.record();b.synchronize();v.append(a.elapsed_time(b)/reps)
 return statistics.median(v),min(v),v
def main():
 BATCH=2560;x=generate_input(BATCH,128,0,780001,"lapack_dense_even_spectrum")
 sks={p:solve_kernel(p) for p in [False,True]}
 for block in [2,4,8]:
  rk=reduce_kernel(block)
  for p,sk in sks.items():
   fn=lambda rr=rk,ss=sk:candidate(x,rr,ss)
   print(block,p,bench(fn,10));o=fn();torch.cuda.synchronize();print(check_implementation(x[:4],(o[0][:4],o[1][:4])))
 print("base",bench(lambda:s._small_n128_eigh(x),10))
if __name__=="__main__":main()
