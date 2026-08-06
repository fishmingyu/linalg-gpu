"""E987: programmatic dependency launch for n176 reduce -> solve.

Both kernels stay on the default CUDA queue.  The reduction triggers its
dependent after every CTA has published reflectors/tri-diagonal data; the
solve is launched with the CUDA programmatic-stream-serialization attribute
and waits before its first read.  This hides only scheduling/tail latency and
does not alter mathematical work or use another stream.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e987_n176_pdl_reduce_solve_bad6f6e3.json"
REDUCE_NAME = "e987_reduce176_block4_pdl"
SOLVE_NAME = "e987_solve176_s23_pdl"


class LaunchValue(ctypes.Union):
    _fields_ = [("pad", ctypes.c_char * 64), ("pss", ctypes.c_int)]


class LaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_char * 4),
        ("value", LaunchValue),
    ]


class LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid_x", ctypes.c_uint),
        ("grid_y", ctypes.c_uint),
        ("grid_z", ctypes.c_uint),
        ("block_x", ctypes.c_uint),
        ("block_y", ctypes.c_uint),
        ("block_z", ctypes.c_uint),
        ("shared_mem", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attributes", ctypes.POINTER(LaunchAttribute)),
        ("attribute_count", ctypes.c_uint),
    ]


def build_kernels():
    reduce_source = sub._E185_N176_BLOCK4_REDUCE_SOURCE.replace(
        sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME, 1
    )
    reduce_tail = ''' if(tid==0){
  eout[mid*N+N-2]=a[(N-1)*N/2+N-2];
  eout[mid*N+N-1]=0.f;
  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];
  dout[mid*N+N-1]=a[(N-1)*N/2+N-1];
  timers[mid*5+1]=clock64();
 }
}'''
    pdl_tail = ''' if(tid==0){
  eout[mid*N+N-2]=a[(N-1)*N/2+N-2];
  eout[mid*N+N-1]=0.f;
  dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];
  dout[mid*N+N-1]=a[(N-1)*N/2+N-1];
  timers[mid*5+1]=clock64();
 }
 __syncthreads();
 if(tid==0){
  __threadfence();
  asm volatile("griddepcontrol.launch_dependents;":::);
 }
}'''
    if reduce_source.count(reduce_tail) != 1:
        raise RuntimeError("n176 reduction tail changed")
    reduce_source = reduce_source.replace(reduce_tail, pdl_tail, 1)

    solve_source = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 88;")
        .replace(sub._E107_SOLVE160_NAME, SOLVE_NAME)
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
        .replace("step < 24", "step < 23")
    )
    solve_source = sub._parallelize_n176_adjacent_mgs(solve_source)
    wait_anchor = "  cg::cluster_group cluster = cg::this_cluster();"
    if solve_source.count(wait_anchor) != 1:
        raise RuntimeError("n176 solve entry changed")
    solve_source = solve_source.replace(
        wait_anchor,
        '  asm volatile("griddepcontrol.wait;":::"memory");\n' + wait_anchor,
        1,
    )
    reduce_image = sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME)
    solve_image = sub._fast_nvrtc_compile(solve_source, SOLVE_NAME)
    return (
        sub.CUDAKernel(reduce_image, REDUCE_NAME),
        sub.CUDAKernel(solve_image, SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


def launch_pdl(kernel, grid, block, args, shared_mem):
    kernel._ensure_dynamic_smem_opt_in(int(shared_mem))
    packed = sub._fast_pack_args(args)
    attribute = LaunchAttribute()
    attribute.id = 6  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attribute.value.pss = 1
    config = LaunchConfig(
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(shared_mem),
        None,
        ctypes.pointer(attribute),
        1,
    )
    driver = sub._fast_ctypes_driver()
    if not hasattr(driver, "cuLaunchKernelEx"):
        raise RuntimeError("CUDA driver has no cuLaunchKernelEx")
    driver.cuLaunchKernelEx.restype = ctypes.c_int
    driver.cuLaunchKernelEx.argtypes = [
        ctypes.POINTER(LaunchConfig),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    error = driver.cuLaunchKernelEx(
        ctypes.byref(config), kernel._func, packed, None
    )
    sub._fast_check(error, f"cuLaunchKernelEx failed for {kernel._func_name}")


@torch.no_grad()
def candidate(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    launch_pdl(
        SOLVE,
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, 42, "dense")
    production_output = sub._e185_fast_n176_eigh(data)
    candidate_output = candidate(data)
    equality = {
        "vectors_max_abs": float(
            (candidate_output[0] - production_output[0]).abs().amax()
        ),
        "values_max_abs": float(
            (candidate_output[1] - production_output[1]).abs().amax()
        ),
        "checker": list(check_implementation(data, candidate_output)),
    }
    functions = {
        "production": lambda: sub._e185_fast_n176_eigh(data),
        "pdl": lambda: candidate(data),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for repeat in range(64):
        order = tuple(functions) if repeat % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["pdl"])
    result = {
        "experiment": "E987 n176 PDL reduce-solve",
        "submission_sha256": digest,
        "equality": equality,
        "timing": {
            "production_median_ms": statistics.median(samples["production"]),
            "pdl_median_ms": statistics.median(samples["pdl"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "samples_ms": samples,
            "paired_savings_ms": savings,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
