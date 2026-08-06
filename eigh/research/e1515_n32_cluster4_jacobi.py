"""E1515: cluster4/DSM n32 Jacobi to increase the public batch20 grid.

Production assigns one 512-thread CTA to each matrix, exposing only 20 CTAs.
This candidate assigns four 128-thread CTAs per matrix.  Rank zero owns A/Q
in shared memory; all ranks access that state through DSM and each owns four
of the sixteen conflict-free Jacobi pairs.  Arithmetic and round-robin order
match production; CTA barriers become cluster barriers.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1515_n32_cluster4_jacobi.json"
NAME = "e1515_n32_cluster4_jacobi"
SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
extern "C" __global__ __cluster_dims__(4,1,1) __launch_bounds__(128,1)
void {NAME}(const float* __restrict__ input,
 float* __restrict__ vectors,float* __restrict__ values,int batch) {{
 constexpr int N=32,PITCH=33,NN=1024;
 cg::cluster_group cluster=cg::this_cluster();
 int rank=cluster.block_rank(),mid=blockIdx.x>>2,tid=threadIdx.x;
 int warp=tid>>5,lane=tid&31,pair=rank*4+warp,gtid=rank*128+tid;
 __shared__ float local_a[N*PITCH],local_q[N*PITCH];
 __shared__ int local_permutation[N],local_converged;
 float* a=cluster.map_shared_rank(local_a,0);
 float* q=cluster.map_shared_rank(local_q,0);
 int* permutation=cluster.map_shared_rank(local_permutation,0);
 int* converged=cluster.map_shared_rank(&local_converged,0);
 if(mid>=batch)return;
 if(rank==0){{
  const float*src=input+(long long)mid*NN;
  for(int linear=tid;linear<NN;linear+=128){{
   int row=linear>>5,col=linear&31;
   local_a[row*PITCH+col]=src[linear];
   local_q[row*PITCH+col]=row==col?1.f:0.f;
  }}
 }}
 cluster.sync();
 #pragma unroll
 for(int sweep=0;sweep<8;++sweep){{
  int rounds=sweep==5?12:31;
  #pragma unroll
  for(int round_id=0;round_id<31;++round_id){{
   if(round_id>=rounds)break;
   int p=pair==0?round_id:(round_id+pair)%31;
   int r=pair==0?31:(round_id-pair+31)%31;
   float c=1.f,s=0.f;
   if(lane==0){{
    float app=a[p*PITCH+p],arr=a[r*PITCH+r];
    float apr=.5f*(a[p*PITCH+r]+a[r*PITCH+p]);
    float tangent=0.f;
    if(fabsf(apr)>1.e-30f){{
     float tau=(arr-app)/(2.f*apr),sgn=tau>=0.f?1.f:-1.f;
     tangent=sgn/(fabsf(tau)+sqrtf(1.f+tau*tau));
    }}
    c=rsqrtf(1.f+tangent*tangent);s=tangent*c;
   }}
   c=__shfl_sync(0xffffffff,c,0);s=__shfl_sync(0xffffffff,s,0);
   float ap=a[lane*PITCH+p],ar=a[lane*PITCH+r];
   float qp=q[lane*PITCH+p],qr=q[lane*PITCH+r];
   a[lane*PITCH+p]=c*ap-s*ar;
   a[lane*PITCH+r]=s*ap+c*ar;
   q[lane*PITCH+p]=c*qp-s*qr;
   q[lane*PITCH+r]=s*qp+c*qr;
   cluster.sync();
   float rp=a[p*PITCH+lane],rr=a[r*PITCH+lane];
   a[p*PITCH+lane]=c*rp-s*rr;
   a[r*PITCH+lane]=s*rp+c*rr;
   cluster.sync();
  }}
  if(sweep>=4){{
   if(rank==0&&warp==0){{
    float block_off=0.f,block_scale=0.f;
    #pragma unroll
    for(int linear=lane;linear<NN;linear+=32){{
     int row=linear>>5,col=linear&31;float mag=fabsf(a[row*PITCH+col]);
     block_scale=fmaxf(block_scale,mag);
     if(row!=col)block_off=fmaxf(block_off,mag);
    }}
    #pragma unroll
    for(int delta=16;delta;delta>>=1){{
     block_off=fmaxf(block_off,__shfl_down_sync(0xffffffff,block_off,delta));
     block_scale=fmaxf(block_scale,__shfl_down_sync(0xffffffff,block_scale,delta));
    }}
    if(lane==0)*converged=block_off<=1.e-4f*block_scale;
   }}
   cluster.sync();
   if(*converged)break;
  }}
 }}
 if(rank==0&&warp==0){{
  float key=a[lane*PITCH+lane];int key_index=lane;
  #pragma unroll
  for(int width=2;width<=N;width<<=1){{
   #pragma unroll
   for(int stride=width>>1;stride;stride>>=1){{
    float other=__shfl_xor_sync(0xffffffff,key,stride);
    int other_index=__shfl_xor_sync(0xffffffff,key_index,stride);
    bool ascending=(lane&width)==0,lower=(lane&stride)==0;
    bool take=(ascending==lower)?other<key:other>key;
    if(take){{key=other;key_index=other_index;}}
   }}
  }}
  permutation[lane]=key_index;values[mid*N+lane]=key;
 }}
 cluster.sync();
 float*out=vectors+(long long)mid*NN;
 for(int linear=gtid;linear<NN;linear+=512){{
  int row=linear>>5,col=linear&31;
  out[linear]=q[row*PITCH+permutation[col]];
 }}
 cluster.sync();
}}
'''


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def candidate(data):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    kernel().launch(
        (data.shape[0] * 4, 1, 1),
        (128, 1, 1),
        (data, vectors, values, data.shape[0]),
    )
    return vectors, values


def matrix(rotation=None):
    declared = 43214 if rotation is None else _combine(43214, rotation)
    return generate_input(20, 32, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix()
    production = sub._small_jacobi_eigh(actual)
    trial = candidate(actual)
    checks = [{
        "rotation": None,
        "checker": list(check_implementation(actual, trial)),
        "q_max_abs": float((production[0] - trial[0]).abs().amax()),
        "l_max_abs": float((production[1] - trial[1]).abs().amax()),
    }]
    for rotation in (17, 5907, 99173, 20260703, 1, 2, 3, 314159):
        data = matrix(rotation)
        output = candidate(data)
        row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
        checks.append(row)
        print("check", row, flush=True)
    timing = None
    if all(row["checker"][0] for row in checks):
        timing = paired(
            lambda: sub._small_jacobi_eigh(actual),
            lambda: candidate(actual),
            256,
        )
    result = {
        "experiment": "E1515 n32 cluster4 DSM Jacobi",
        "submission_sha256": EXPECTED,
        "checks": checks,
        "timing": timing,
        "decision": "PROMOTE" if (
            timing is not None
            and timing["paired_saving_median_ms"] >= 0.005
            and timing["wins"] >= 192
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
