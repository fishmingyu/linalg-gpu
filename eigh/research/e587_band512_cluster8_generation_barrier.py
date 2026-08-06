"""E587: cluster-wide barrier between reflector generation and tile updates."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import check_implementation,generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

NAME="e587_band32_n512_cluster8_generation_barrier"

@functools.cache
def kernel():
 src=sub._e214_n512_cluster8_source().replace(sub._E214_N512_CLUSTER8_NAME,NAME,1)
 marker="""            __syncthreads();
        }

        // Only rank 0 owns the prefix row/column.
"""
 if src.count(marker)!=1:raise RuntimeError("reflector-chain marker changed")
 src=src.replace(marker,"""            __syncthreads();
        }
        // Every CTA duplicates the reflector chain in local shared memory.
        // Publish completion before any rank mutates source tiles needed by
        // a slower rank's chain.
        cluster.sync();

        // Only rank 0 owns the prefix row/column.
""",1)
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,NAME),NAME)

@torch.no_grad()
def reduce(matrix):
 output=matrix.clone();reflectors=torch.empty((matrix.shape[0],512,16,64),device=matrix.device)
 kernel().launch((matrix.shape[0]*8,1,1),(512,1,1),(output,reflectors));return output,reflectors

@torch.no_grad()
def band_solve(band):
 old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=reduce
 try:return sub._mixed512_owned_exact_packed(band[:0],band,0)[1]
 finally:sub._e214_band32_to_tridiagonal_n512=old

@torch.no_grad()
def parent(data,candidate=True):
 if not candidate:return sub.custom_kernel(data)
 old=sub._e214_band32_to_tridiagonal_n512;sub._e214_band32_to_tridiagonal_n512=reduce
 try:return sub.custom_kernel(data)
 finally:sub._e214_band32_to_tridiagonal_n512=old

@torch.no_grad()
def main():
 data=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");band=data[sub.mixed_profile_masks(data)["band"]].contiguous();reference=None
 for i in range(40):
  out=band_solve(band);torch.cuda.synchronize();checked=check_implementation(band,out)
  if reference is None:reference=(out[0].clone(),out[1].clone())
  diff=max(float((x-y).abs().amax()) for x,y in zip(out,reference));print(i,checked,"diff",diff,flush=True)
 funcs={"production":lambda:parent(data,False),"barrier":lambda:parent(data,True)}
 for f in funcs.values():f()
 torch.cuda.synchronize();samples={k:[] for k in funcs};outputs={};deltas=[]
 for pair in range(24):
  order=("production","barrier") if pair%2==0 else ("barrier","production");local={}
  for name in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();outputs[name]=funcs[name]();b.record();b.synchronize();local[name]=a.elapsed_time(b);samples[name].append(local[name])
  deltas.append(local["barrier"]-local["production"])
 for name in funcs:print(name,statistics.median(samples[name]),samples[name],check_implementation(data,outputs[name]),flush=True)
 print("delta",statistics.median(deltas),"faster",sum(x<0 for x in deltas),flush=True)
if __name__=="__main__":main()
