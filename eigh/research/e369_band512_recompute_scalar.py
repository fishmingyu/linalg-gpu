"""Trade redundant warp dots for two fewer B32 update barriers."""
from __future__ import annotations
import functools,statistics,torch
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache
@functools.cache
def kernel(named):
 name=f"e369_band512_recompute_{int(named)}";src=sub._e214_n512_cluster8_source().replace(sub._E214_N512_CLUSTER8_NAME,name)
 diag_old='''            __syncthreads();
            if (local_warp == 0) {
                float projection = 0.0f;
                if (lane < length) {
                    projection += vectors[block][lane]
                        * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    projection += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                projection = warp_sum(projection);
                if (lane == 0) scalar[subgroup] = projection;
            }
            __syncthreads();
            const float diagonal_scalar = scalar[subgroup];'''
 diag_new='''            __syncthreads();
            float diagonal_projection = 0.0f;
            if (lane < length) {
                diagonal_projection += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }
            if (lane + 32 < length) {
                diagonal_projection += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }
            diagonal_projection = warp_sum(diagonal_projection);
            const float diagonal_scalar = __shfl_sync(
                0xffffffffu, diagonal_projection, 0);'''
 cross_old='''            __syncthreads();
            if (local_warp == 0) {
                float cross = 0.0f;
                if (lane < length) {
                    cross += vectors[block][lane] * right_projection[subgroup][lane];
                }
                if (lane + 32 < length) {
                    cross += vectors[block][lane + 32]
                        * right_projection[subgroup][lane + 32];
                }
                cross = warp_sum(cross);
                if (lane == 0) scalar[subgroup] = cross;
            }
            __syncthreads();
            const float cross_scalar = scalar[subgroup];'''
 cross_new='''            __syncthreads();
            float cross_projection = 0.0f;
            if (lane < length) {
                cross_projection += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }
            if (lane + 32 < length) {
                cross_projection += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }
            cross_projection = warp_sum(cross_projection);
            const float cross_scalar = __shfl_sync(
                0xffffffffu, cross_projection, 0);'''
 assert diag_old in src and cross_old in src;src=src.replace(diag_old,diag_new).replace(cross_old,cross_new)
 if named:
  marker='''extern "C" __global__ __cluster_dims__(8, 1, 1)''';helper='''__device__ __forceinline__ void subgroup_sync(bool paired, int subgroup) {
    if (paired) asm volatile("bar.sync %0, 256;" :: "r"(subgroup + 1) : "memory");
    else __syncthreads();
}

''';src=src.replace(marker,helper+marker,1);begin=src.index("        for (int block_wave = rank;");end=src.index("        cluster.sync();",begin);seg=src[begin:end];assert seg.count("__syncthreads();")==5;seg=seg.replace("__syncthreads();","subgroup_sync(paired, subgroup);");src=src[:begin]+seg+src[end:]
 return sub.CUDAKernel(sub._fast_nvrtc_compile(src,name),name)
@torch.no_grad()
def reduce(x,named):
 out=x.clone();r=torch.empty((x.shape[0],512,16,64),device=x.device);kernel(named).launch((x.shape[0]*8,1,1),(512,1,1),(out,r));return out,r
@torch.no_grad()
def main():
 x=generate_input(640,512,2,benchmark_input_seed(770001),"mixed");x=x[sub.mixed_profile_masks(x)["band"]].contiguous();base=sub._e214_band32_to_tridiagonal_n512(x);funcs={"base":lambda:sub._e214_band32_to_tridiagonal_n512(x),"full":lambda:reduce(x,False),"named":lambda:reduce(x,True)};samples={k:[] for k in funcs}
 for k in ("full","named"):
  out=funcs[k]();print(k,"tri_diff",(base[0]-out[0]).abs().max().item(),flush=True)
 for rep in range(18):
  names=tuple(funcs);shift=rep%3;order=names[shift:]+names[:shift]
  for k in order:
   clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True);a.record();o=funcs[k]();b.record();b.synchronize();samples[k].append(a.elapsed_time(b))
 med={k:statistics.median(v) for k,v in samples.items()};print("samples",samples);print("medians",med,{k:med['base']/v for k,v in med.items()})
if __name__=="__main__":main()
