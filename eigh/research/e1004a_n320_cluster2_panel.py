"""E1004a: cluster-2 distributed n320 B4 reducer-panel feasibility.

The prototype executes the first eight B=4 packets (32 reflectors).  Rank 0
owns packed rows 0..159 and rank 1 owns rows 160..319.  Both ranks use 1024
threads and G=4 matvec ownership, halving the per-row dot critical path versus
production's single-CTA G=2 reducer.  FP32 norms, coefficients, reflectors,
and updates are retained.  Cross-rank state is read through DSM and scalar
reductions use cluster synchronization.

This is deliberately a panel feasibility screen, not a full solver.  It stops
unless measured per-wave speedup reaches the required 1.87x.  Research-only,
source locked, default CUDA queue, no custom streams/events.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "25439fdc63592f62d7bcbf06c36d94282f81434419180fd9a66c8d171250edb9"
OUTPUT = ROOT / "results/e1004a_n320_cluster2_panel_25439fdc.json"
PRODUCTION_NAME = "e1004a_reduce320_first8_production"
CANDIDATE_NAME = "e1004a_reduce320_first8_cluster2"
N = 320
HALF = 160
B = 4
PANELS = 8
REFLECTORS = B * PANELS
TRI = N * (N + 1) // 2
SHARED_BYTES = sub._E147_REDUCE320_SHARED_BYTES


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def production_source() -> str:
    source = sub._e147_reduce320_source()
    source = source.replace(sub._E147_REDUCE320_NAME, PRODUCTION_NAME)
    anchor = "for(int panel=0;panel<N-2;panel+=B){"
    if source.count(anchor) != 1:
        raise RuntimeError("production packet loop changed")
    return source.replace(
        anchor,
        f"for(int panel=0;panel<{REFLECTORS};panel+=B){{",
        1,
    )


CANDIDATE_SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
constexpr int N=320,TRI=N*(N+1)/2,B=4,PANELS={PANELS},HALF=160;
extern "C" __global__ __cluster_dims__(2,1,1) __launch_bounds__(1024,1)
void {CANDIDATE_NAME}(
 const float*__restrict__ input,float*__restrict__ saved,
 float*__restrict__ dout,float*__restrict__ eout,int batch) {{
 cg::cluster_group cluster=cg::this_cluster();
 int rank=cluster.block_rank();
 int mid=(int)blockIdx.x>>1,tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 if(mid>=batch)return;
 extern __shared__ float sm[];
 float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;
 float*coeff_a=scratch+32,*coeff_b=coeff_a+B;
 float*a0=cluster.map_shared_rank(a,0),*a1=cluster.map_shared_rank(a,1);
 float*V0=a0+TRI,*V1=a1+TRI,*W0=V0+B*N,*W1=V1+B*N;
 float*x0=W0+B*N,*x1=W1+B*N,*s0=x0+N,*s1=x1+N;
 float*ca0=s0+32,*cb0=ca0+B,*ca1=s1+32,*cb1=ca1+B;
 const float*src=input+(long long)mid*N*N;
 float*sv=saved+(long long)mid*N*N;
 int row_first=rank*HALF,row_last=row_first+HALF;
 for(int row=row_first;row<row_last;++row)if(tid<=row)
   a[row*(row+1)/2+tid]=src[row*N+tid];
 cluster.sync();

 for(int panel=0;panel<PANELS*B;panel+=B){{
  #pragma unroll
  for(int p=0;p<B;++p){{
   int col=panel+p,begin=col+1,length=N-begin;
   int own_begin=max(begin,row_first),own_length=row_last-own_begin;
   float local=0.f;
   for(int i=tid;i<own_length;i+=blockDim.x){{
    int row=own_begin+i;
    float value=a[row*(row+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      value-=V[h*N+row]*W0[h*N+col]+W[h*N+row]*V0[h*N+col];
    xvec[row]=value;
    local=fmaf(value,value,local);
   }}
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     local+=__shfl_down_sync(0xffffffff,local,sh);
   if(lane==0)scratch[warp]=local;
   __syncthreads();
   float total=tid<32?scratch[tid]:0.f;
   if(tid<32){{
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }}
   cluster.sync();
   if(rank==0&&tid==0)s0[0]+=s1[0];
   cluster.sync();
   float first=(begin<HALF?x0:x1)[begin];
   float norm=sqrtf(s0[0]),beta=-copysignf(norm,first);
   float rn=sqrtf(fmaxf(2.f*norm*(norm+fabsf(first)),0.f));
   float inv=rn>0.f?1.f/rn:0.f;
   if(rank==0&&tid==0){{
    eout[mid*N+col]=beta;
    float dv=a0[col*(col+1)/2+col];
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      dv-=2.f*V0[h*N+col]*W0[h*N+col];
    dout[mid*N+col]=dv;
   }}
   for(int i=tid;i<own_length;i+=blockDim.x){{
    int row=own_begin+i;
    float value=xvec[row];
    if(row==begin)value-=beta;
    value*=inv;
    V[p*N+row]=value;
    sv[col*N+row]=value;
   }}
   cluster.sync();

   if(warp<p){{
    float da=0.f,db=0.f;
    for(int row=own_begin+lane;row<row_last;row+=32){{
     da=fmaf(W[warp*N+row],V[p*N+row],da);
     db=fmaf(V[warp*N+row],V[p*N+row],db);
    }}
    #pragma unroll
    for(int sh=16;sh;sh>>=1){{
     da+=__shfl_down_sync(0xffffffff,da,sh);
     db+=__shfl_down_sync(0xffffffff,db,sh);
    }}
    if(lane==0){{coeff_a[warp]=da;coeff_b[warp]=db;}}
   }}
   cluster.sync();
   if(rank==0&&tid<p){{ca0[tid]+=ca1[tid];cb0[tid]+=cb1[tid];}}
   cluster.sync();

   constexpr int G=4;
   int mlane=tid&(G-1),local_row=tid/G;
   float product=0.f;
   int gr=row_first+local_row;
   if(local_row<HALF&&gr>=begin){{
    for(int gc=begin+mlane;gc<N;gc+=G){{
     int rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
     float*ap=rr<HALF?a0:a1;
     float*vp=gc<HALF?V0:V1;
     product=fmaf(ap[rr*(rr+1)/2+cc],vp[p*N+gc],product);
    }}
   }}
   #pragma unroll
   for(int sh=G/2;sh;sh>>=1)
     product+=__shfl_down_sync(0xffffffff,product,sh);
   float lp=0.f;
   if(mlane==0&&local_row<HALF&&gr>=begin){{
    #pragma unroll
    for(int h=0;h<B;++h)if(h<p)
      product-=V[h*N+gr]*ca0[h]+W[h*N+gr]*cb0[h];
    W[p*N+gr]=product;
    lp=V[p*N+gr]*product;
   }}
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     lp+=__shfl_down_sync(0xffffffff,lp,sh);
   if(lane==0)scratch[warp]=lp;
   __syncthreads();
   total=tid<32?scratch[tid]:0.f;
   if(tid<32){{
    #pragma unroll
    for(int sh=16;sh;sh>>=1)
      total+=__shfl_down_sync(0xffffffff,total,sh);
    if(tid==0)scratch[0]=total;
   }}
   cluster.sync();
   if(rank==0&&tid==0)s0[0]+=s1[0];
   cluster.sync();
   float projection=s0[0];
   for(int row=own_begin+tid;row<row_last;row+=blockDim.x)
    W[p*N+row]=2.f*(W[p*N+row]-projection*V[p*N+row]);
   cluster.sync();
  }}

  int begin=panel+B;
  int own_begin=max(begin,row_first),own_length=row_last-own_begin;
  constexpr int PAIRS=16,ROWS=64;
  int tr=tid/PAIRS,tp=tid-tr*PAIRS;
  for(int rb=0;rb<own_length;rb+=ROWS){{
   int i=rb+tr;
   if(i<own_length){{
    int gr=own_begin+i,global_i=gr-begin;
    for(int cb=0;cb<=global_i;cb+=2*PAIRS){{
     int j=cb+2*tp;
     if(j<=global_i){{
      int gc=begin+j;
      float value=a[gr*(gr+1)/2+gc];
      #pragma unroll
      for(int h=0;h<B;++h){{
       float*vp=gc<HALF?V0:V1;
       float*wp=gc<HALF?W0:W1;
       value-=V[h*N+gr]*wp[h*N+gc]+W[h*N+gr]*vp[h*N+gc];
      }}
      a[gr*(gr+1)/2+gc]=value;
      asm volatile(""::"f"(value));
      if(j+1<=global_i){{
       ++gc;
       value=a[gr*(gr+1)/2+gc];
       #pragma unroll
       for(int h=0;h<B;++h){{
        float*vp=gc<HALF?V0:V1;
        float*wp=gc<HALF?W0:W1;
        value-=V[h*N+gr]*wp[h*N+gc]+W[h*N+gr]*vp[h*N+gc];
       }}
       a[gr*(gr+1)/2+gc]=value;
       asm volatile(""::"f"(value));
      }}
     }}
    }}
   }}
  }}
  cluster.sync();
 }}
}}
'''


@lru_cache(maxsize=1)
def production_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(production_source(), PRODUCTION_NAME),
        PRODUCTION_NAME,
    )


@lru_cache(maxsize=1)
def candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(CANDIDATE_SOURCE, CANDIDATE_NAME),
        CANDIDATE_NAME,
    )


def mixed() -> torch.Tensor:
    return generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )


@torch.no_grad()
def capture_projected(data: torch.Tensor) -> torch.Tensor:
    captured = []
    original = sub.owned_eigh_n320

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = original
    del output
    if len(captured) != 1:
        raise RuntimeError(f"projected capture count: {len(captured)}")
    return captured[0]


def buffers(batch: int, device) -> dict:
    return {
        "saved": torch.zeros((batch, N, N), device=device),
        "diagonal": torch.zeros((batch, N), device=device),
        "off": torch.zeros((batch, N), device=device),
        "timers": torch.empty((batch, 5), device=device, dtype=torch.int64),
    }


@torch.no_grad()
def launch_production(matrix: torch.Tensor, output: dict):
    production_kernel().launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (
            matrix,
            output["saved"],
            output["diagonal"],
            output["off"],
            output["timers"],
        ),
        shared_mem=SHARED_BYTES,
    )
    return output["off"]


@torch.no_grad()
def launch_candidate(matrix: torch.Tensor, output: dict):
    candidate_kernel().launch(
        (matrix.shape[0] * 2, 1, 1),
        (1024, 1, 1),
        (
            matrix,
            output["saved"],
            output["diagonal"],
            output["off"],
            matrix.shape[0],
        ),
        shared_mem=SHARED_BYTES,
    )
    return output["off"]


def synchronized_ms(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired(functions: dict, pairs: int = 24) -> dict:
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    speedups = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = synchronized_ms(functions[name])
            samples[name].append(row[name])
        speedups.append(row["production"] / row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "latency_speedup_median": statistics.median(speedups),
        "candidate_faster": sum(value > 1.0 for value in speedups),
        "samples_ms": samples,
        "paired_speedups": speedups,
    }


def theory_ledger() -> dict:
    remote_matvec = 0
    remote_update_pairs = 0
    total_matvec = 0
    total_update_pairs = 0
    production_critical = 0
    candidate_critical = 0
    for col in range(REFLECTORS):
        begin = col + 1
        length = N - begin
        low = max(0, HALF - begin)
        high = N - HALF
        total_matvec += length * length
        remote_matvec += low * high
        production_critical += (length + 1) // 2
        candidate_critical += (length + 3) // 4
    for panel in range(PANELS):
        begin = (panel + 1) * B
        length = N - begin
        low = max(0, HALF - begin)
        high = N - HALF
        total_update_pairs += length * (length + 1) // 2
        remote_update_pairs += low * high
    # Each remote trailing pair reads V and W for the low-column endpoint for
    # all four packet reflectors.  Rank0 matvec has one remote A and V read.
    remote_float_lower = remote_matvec * 2 + remote_update_pairs * 2 * B
    return {
        "panels": PANELS,
        "reflectors": REFLECTORS,
        "production_g": 2,
        "candidate_g": 4,
        "production_dot_critical_units": production_critical,
        "candidate_dot_critical_units": candidate_critical,
        "ideal_dot_speedup": production_critical / candidate_critical,
        "total_matvec_entries": total_matvec,
        "remote_dsm_matvec_entries": remote_matvec,
        "remote_dsm_matvec_fraction": remote_matvec / total_matvec,
        "total_trailing_lower_entries": total_update_pairs,
        "remote_dsm_update_pairs": remote_update_pairs,
        "remote_dsm_float_lower_bound": remote_float_lower,
        "remote_dsm_mib_lower_bound": remote_float_lower * 4 / 2**20,
        "cluster_syncs_per_reflector": 7,
        "cluster_syncs_per_panel_tail": 1,
        "cluster_syncs_total": 7 * REFLECTORS + PANELS,
        "required_wave_speedup": 1.87,
    }


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    production_kernel()
    candidate_kernel()
    data = mixed()
    projected = capture_projected(data)
    batch = projected.shape[0]
    production_output = buffers(batch, projected.device)
    candidate_output = buffers(batch, projected.device)
    launch_production(projected, production_output)
    launch_candidate(projected, candidate_output)
    torch.cuda.synchronize()

    saved_slice = (slice(None), slice(0, REFLECTORS), slice(None))
    saved_difference = (
        production_output["saved"][saved_slice]
        - candidate_output["saved"][saved_slice]
    )
    diag_difference = (
        production_output["diagonal"][:, :REFLECTORS]
        - candidate_output["diagonal"][:, :REFLECTORS]
    )
    off_difference = (
        production_output["off"][:, :REFLECTORS]
        - candidate_output["off"][:, :REFLECTORS]
    )
    numerical = {
        "projected_batch": batch,
        "saved_max_abs": float(saved_difference.abs().amax()),
        "saved_relative_fro": float(
            saved_difference.norm()
            / production_output["saved"][saved_slice].norm().clamp_min(1.0e-30)
        ),
        "diagonal_max_abs": float(diag_difference.abs().amax()),
        "diagonal_relative_fro": float(
            diag_difference.norm()
            / production_output["diagonal"][:, :REFLECTORS].norm().clamp_min(1.0e-30)
        ),
        "off_max_abs": float(off_difference.abs().amax()),
        "off_relative_fro": float(
            off_difference.norm()
            / production_output["off"][:, :REFLECTORS].norm().clamp_min(1.0e-30)
        ),
        "candidate_finite": bool(
            torch.isfinite(candidate_output["saved"][saved_slice]).all().item()
            and torch.isfinite(candidate_output["diagonal"][:, :REFLECTORS]).all().item()
            and torch.isfinite(candidate_output["off"][:, :REFLECTORS]).all().item()
        ),
    }
    print("numerical", numerical, flush=True)

    first76 = projected[:76]
    production76 = buffers(76, projected.device)
    candidate76 = buffers(76, projected.device)
    latency = paired(
        {
            "production": lambda: launch_production(first76, production76),
            "candidate": lambda: launch_candidate(first76, candidate76),
        }
    )
    throughput = paired(
        {
            "production": lambda: launch_production(projected, production_output),
            "candidate": lambda: launch_candidate(projected, candidate_output),
        }
    )
    production_wave = throughput["production_median_ms"] / 3.0
    candidate_wave = throughput["candidate_median_ms"] / 5.0
    wave_speedup = production_wave / candidate_wave
    timing = {
        "batch76_one_cluster_wave": latency,
        "batch_full": throughput,
        "production_wave_ms": production_wave,
        "candidate_cluster_wave_ms": candidate_wave,
        "wave_speedup": wave_speedup,
        "full_reducer_candidate_projection_ms": 5.0 * 1.563 / wave_speedup,
        "target_candidate_cluster_wave_full_reducer_ms": 0.838,
    }
    theory = theory_ledger()
    decision = (
        "CONTINUE_FULL_SOLVER"
        if numerical["candidate_finite"]
        and numerical["saved_relative_fro"] <= 1.0e-3
        and numerical["diagonal_relative_fro"] <= 1.0e-3
        and numerical["off_relative_fro"] <= 1.0e-3
        and wave_speedup >= 1.87
        else "NO_GO_PANEL"
    )
    result = {
        "experiment": "E1004a n320 cluster2 distributed B4 panel feasibility",
        "source_sha256": observed,
        "default_queue_only": True,
        "numerical": numerical,
        "theory": theory,
        "timing": timing,
        "decision": decision,
        "source_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"theory": theory, "timing": timing, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
