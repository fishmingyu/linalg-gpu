"""Use independent named barriers for the two B32 update subgroups."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
NAME="e368_band32_n512_cluster8_named_barrier"
@functools.cache
def kernel():
 src=sub._e214_n512_cluster8_source().replace(sub._E214_N512_CLUSTER8_NAME,NAME)
 marker='''extern "C" __global__ __cluster_dims__(8, 1, 1)'''
 helper='''__device__ __forceinline__ void subgroup_sync(bool paired, int subgroup) {
    if (paired) {
        asm volatile("bar.sync %0, 256;" :: "r"(subgroup + 1) : "memory");
    } else {
        __syncthreads();
    }
}

'''
 assert marker in src;src=src.replace(marker,helper+marker,1)
 begin=src.index("        for (int block_wave = rank;")
 end=src.index("        cluster.sync();",begin)
 segment=src[begin:end];count=segment.count("__syncthreads();");assert count==7,count
 segment=segment.replace("__syncthreads();","subgroup_sync(paired, subgroup);")
 src=src[:begin]+segment+src[end:]
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,NAME),NAME)
@torch.no_grad()
def reduce(matrix):
 out=matrix.clone();refl=torch.empty((matrix.shape[0],512,16,64),device=matrix.device)
 kernel().launch((matrix.shape[0]*8,1,1),(512,1,1),(out,refl));return out,refl
def timed(fn,repeats=12):
 fn();torch.cuda.synchronize();s=[];out=None
 for _ in range(repeats):
  clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();out=fn();b.record();b.synchronize();s.append(a.elapsed_time(b))
 return statistics.median(s),s,out
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=x[sub.mixed_profile_masks(x)["band"]].contiguous();base=sub._e214_band32_to_tridiagonal_n512(band);cand=reduce(band)
 print("max_tri",(base[0]-cand[0]).abs().max().item(),"max_refl",(base[1]-cand[1]).abs().max().item(),flush=True)
 funcs={"base":lambda:sub._e214_band32_to_tridiagonal_n512(band),"candidate":lambda:reduce(band)};samples={k:[] for k in funcs}
 for repeat in range(16):
  order=("base","candidate") if repeat%2==0 else ("candidate","base")
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=funcs[name]();b.record();b.synchronize();samples[name].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};print(f"samples={samples}");print(f"medians={med} speedup={med['base']/med['candidate']:.5f}")
if __name__=="__main__":main()
