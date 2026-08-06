"""E1630: fuse E1629 scaling into reduction and Jacobi value stores."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1628_n176_device_jacobi_fallback import SOURCE_TEMPLATE
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1aef26cd4c7074b826dc190d4181ce929b6ec10f9e37edad1b9ad80f28957db1"
OUTPUT = ROOT / "results/e1630_n176_fused_scale_device_fallback.json"
ORIGINAL = sub._e185_guarded_n176_eigh
SWEEPS = 8
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828, 999)
REDUCE_NAME = "e1630_reduce176_fused_conditional_scale"
JACOBI_NAME = "e1630_n176_device_jacobi_s8_scaled"


def production_reducer_source():
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
        "constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;", 1,
    ).replace(
        " for(int row=0;row<N;++row)if(tid<=row)\n   a[row*(row+1)/2+tid]=src[row*N+tid];",
        " for(int index=tid;index<N*N;index+=blockDim.x){\n"
        "   int row=index/N,col=index-row*N;\n"
        "   if(col<=row)a[row*STRIDE+col]=src[index];\n }", 1,
    )
    for old, new in (
        ("a[row*(row+1)/2+col]", "a[row*STRIDE+col]"),
        ("a[col*(col+1)/2+col]", "a[col*STRIDE+col]"),
        ("a[rr*(rr+1)/2+cc]", "a[rr*STRIDE+cc]"),
        ("a[packed]", "a[gr*STRIDE+gc]"),
        ("a[packed+1]", "a[gr*STRIDE+gc+1]"),
        ("a[(N-1)*N/2+N-2]", "a[(N-1)*STRIDE+N-2]"),
        ("a[(N-2)*(N-1)/2+N-2]", "a[(N-2)*STRIDE+N-2]"),
        ("a[(N-1)*N/2+N-1]", "a[(N-1)*STRIDE+N-1]"),
    ):
        source = source.replace(old, new)
    return source.replace("     int packed=gr*(gr+1)/2+gc;\n", "")


def fused_reducer_source():
    source = production_reducer_source().replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME, 1)
    old_signature = """ float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,
 unsigned long long*__restrict__ timers){"""
    new_signature = """ float*__restrict__ saved,float*__restrict__ dout,float*__restrict__ eout,
 float*__restrict__ scales,unsigned long long*__restrict__ timers){"""
    if source.count(old_signature) != 1: raise RuntimeError("reducer signature anchor changed")
    source = source.replace(old_signature, new_signature, 1)
    old_load = """ for(int index=tid;index<N*N;index+=blockDim.x){
   int row=index/N,col=index-row*N;
   if(col<=row)a[row*STRIDE+col]=src[index];
 }
 __syncthreads();"""
    new_load = """ float local_maximum=0.f;
 for(int index=tid;index<N*N;index+=blockDim.x){
   int row=index/N,col=index-row*N;
   float value=src[index];
   local_maximum=fmaxf(local_maximum,fabsf(value));
   if(col<=row)a[row*STRIDE+col]=value;
 }
 #pragma unroll
 for(int sh=16;sh;sh>>=1)
   local_maximum=fmaxf(local_maximum,
     __shfl_down_sync(0xffffffff,local_maximum,sh));
 if(lane==0)scratch[warp]=local_maximum;
 __syncthreads();
 float maximum=tid<24?scratch[tid]:0.f;
 if(tid<32){
   #pragma unroll
   for(int sh=16;sh;sh>>=1)
     maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,sh));
   if(tid==0){
     float scale=maximum>0.f&&(maximum<1.0e-4f||maximum>1.0e4f)
       ?maximum:1.f;
     scratch[0]=1.f/scale;
     scales[mid]=scale;
   }
 }
 __syncthreads();
 float inverse_scale=scratch[0];
 for(int index=tid;index<N*N;index+=blockDim.x){
   int row=index/N,col=index-row*N;
   if(col<=row)a[row*STRIDE+col]*=inverse_scale;
 }
 __syncthreads();"""
    if source.count(old_load) != 1: raise RuntimeError("reducer input anchor changed")
    return source.replace(old_load, new_load, 1)


def scaled_jacobi_source():
    source = SOURCE_TEMPLATE.replace("KERNEL_NAME", JACOBI_NAME).replace("SWEEP_COUNT", str(SWEEPS))
    source = source.replace(
        "float* __restrict__ q_workspace,\n    int batch)",
        "float* __restrict__ q_workspace,\n    const float* __restrict__ scales,\n    int batch)", 1,
    )
    source = source.replace(
        "const long long value_base = (long long)matrix * N;",
        "const long long value_base = (long long)matrix * N;\n"
        "  const float matrix_scale = scales[matrix];", 1,
    )
    source = source.replace(
        "if (!unsafe) return;",
        "if (!unsafe) {\n"
        "    if (tid < N) values[value_base + tid] *= matrix_scale;\n"
        "    return;\n  }", 1,
    )
    source = source.replace(
        "if (tid < N) values[value_base + tid] = a[sorted[tid] * N + sorted[tid]];",
        "if (tid < N) values[value_base + tid] =\n"
        "      a[sorted[tid] * N + sorted[tid]] * matrix_scale;", 1,
    )
    # E1628's corrected bounded Jacobi angle.
    source = source.replace(
        """const float angle = 0.5f * atan2f(2.0f * apq, aqq - app);
        cosine[tid] = cosf(angle);
        sine[tid] = sinf(angle);""",
        """float c = 1.0f, s = 0.0f;
        if (apq != 0.0f && isfinite(apq)) {
          const float tau = (aqq - app) / (2.0f * apq);
          const float t = copysignf(1.0f, tau)
              / (fabsf(tau) + sqrtf(1.0f + tau * tau));
          c = rsqrtf(1.0f + t * t);
          s = t * c;
        }
        cosine[tid] = c;
        sine[tid] = s;""", 1,
    )
    return source


@lru_cache(maxsize=1)
def reducer_kernel(): return sub.CUDAKernel(sub._fast_nvrtc_compile(fused_reducer_source(), REDUCE_NAME), REDUCE_NAME)


@lru_cache(maxsize=1)
def jacobi_kernel(): return sub.CUDAKernel(sub._fast_nvrtc_compile(scaled_jacobi_source(), JACOBI_NAME), JACOBI_NAME)


@torch.no_grad()
def device_guarded(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data); values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data); diagonal = torch.empty_like(values); off = torch.empty_like(values)
    scales = torch.empty((batch,), device=data.device); timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reducer_kernel().launch((batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, scales, timers), shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES)
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1), (256, 1, 1), (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES)
    workspace = torch.empty_like(vectors)
    jacobi_kernel().launch((batch, 1, 1), (256, 1, 1),
        (diagonal, off, vectors, values, workspace, scales, batch), shared_mem=176 * 176 * 4)
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e185_guarded_n176_eigh = device_guarded if enabled else ORIGINAL
    try: yield
    finally: sub._e185_guarded_n176_eigh = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


def elapsed(data, enabled):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = parent(data, enabled); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(data, pairs=120):
    for enabled in (False, True): parent(data, enabled)
    torch.cuda.synchronize(); samples = {"production": [], "candidate": []}; savings = []
    for index in range(pairs):
        sequence = (False, True) if index % 2 == 0 else (True, False); row = {}
        for enabled in sequence:
            label = "candidate" if enabled else "production"; row[label] = elapsed(data, enabled); samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {"medians_ms": {name: statistics.median(values) for name, values in samples.items()},
            "paired_saving_median_ms": statistics.median(savings), "wins": sum(value > 0 for value in savings), "pairs": pairs}


def specs():
    common = (("dense", 2), ("dense", 4), ("spectrum", 4), ("psd", 2), ("rankdef", 0),
              ("nearrank", 0), ("repeated", 0), ("clustered", 0), ("diagonal", 2), ("band", 0),
              ("rowscale", 0), ("mixed", 2))
    return ([(case, cond, 217000 + i) for i, (case, cond) in enumerate(common)] +
            [(case, 0, 317000 + i) for i, case in enumerate(sorted(reference._LAPACK_CASE_TYPES))])


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    public = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    baseline = parent(public, False); candidate = parent(public, True)
    result = {"experiment": "E1630 fused-scale n176 device fallback", "submission_sha256": digest,
              "public": {"checker": list(check_implementation(public, candidate)),
                         "vectors_bitwise": bool(torch.equal(baseline[0], candidate[0])),
                         "values_bitwise": bool(torch.equal(baseline[1], candidate[1])), "timing": paired(public)},
              "stress": [], "rotations": []}
    print("public", result["public"], flush=True)
    for case, cond, seed in specs():
        data = generate_input(8, 176, cond, benchmark_input_seed(seed), case); output = parent(data, True)
        row = {"case": case, "cond": cond, "seed": seed, "checker": list(check_implementation(data, output)),
               "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())}
        result["stress"].append(row)
        if not row["checker"][0]: print("FAIL", row, flush=True)
        del data, output
    print("stress", sum(row["checker"][0] for row in result["stress"]), "/", len(result["stress"]), flush=True)
    if result["public"]["checker"][0] and result["public"]["timing"]["paired_saving_median_ms"] >= 0.025 and all(row["checker"][0] and row["finite"] for row in result["stress"]):
        for rotation in ROTATIONS:
            data = generate_input(40, 176, 1, benchmark_input_seed(_combine(423011, rotation)), "dense")
            output = parent(data, True); row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
            result["rotations"].append(row); print("rotation", row, flush=True); del data, output
    result["decision"] = "PROMOTE" if len(result["rotations"]) == len(ROTATIONS) and all(row["checker"][0] for row in result["rotations"]) else "NO_GO"
    result["submission_modified"] = False; OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__": main()
