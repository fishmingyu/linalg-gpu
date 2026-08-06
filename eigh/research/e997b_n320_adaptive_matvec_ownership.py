"""E997b: active-length-aware lane ownership in the n320 reducer.

The production CTA fixes two lanes per symmetric matvec row so 1024 threads
cover the initial 319 active rows.  As Householder reduction shrinks the
active matrix, most threads become idle.  These variants expand each row to
4/8/16/32 lanes at exact coverage boundaries while retaining B=4 packets,
every FP32 reflector/checkpoint, and the reduction/solve DAG.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e997b_n320_adaptive_matvec_ownership_e33fa851.json"
ORIGINAL_ACCESSOR = sub._e147_reduce320_kernel
ROTATIONS = (17, 5907)


@lru_cache(maxsize=None)
def candidate_kernel(mode: str):
    name = f"e997b_reduce320_{mode}"
    source = sub._e147_reduce320_source()
    source = source.replace(sub._E147_REDUCE320_NAME, name)
    anchor = "constexpr int G=2;"
    if source.count(anchor) != 1:
        raise RuntimeError("n320 matvec ownership anchor changed")
    if mode == "g4":
        replacement = "const int G=length<=256?4:2;"
    elif mode == "adaptive":
        replacement = (
            "const int G=length<=32?32:(length<=64?16:"
            "(length<=128?8:(length<=256?4:2)));"
        )
    elif mode.startswith("tiled_g"):
        group = int(mode.removeprefix("tiled_g"))
        if group not in (4, 8, 16, 32):
            raise ValueError(mode)
        old = '''   constexpr int G=2;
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
   }
'''
        new = f'''   constexpr int G={group},ROWS_PER_PASS=1024/G;
   int mlane=tid&(G-1),local_row=tid/G;
   float lp=0.f;
   for(int row_base=0;row_base<length;row_base+=ROWS_PER_PASS){{
    int row=row_base+local_row;
    float product=0.f;
    if(row<length){{
     int gr=begin+row;
     for(int j=mlane;j<length;j+=G){{
      int gc=begin+j,rr=gr>=gc?gr:gc,cc=gr>=gc?gc:gr;
      product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);
     }}
    }}
    #pragma unroll
    for(int sh=G/2;sh;sh>>=1)
      product+=__shfl_down_sync(0xffffffff,product,sh);
    if(mlane==0&&row<length){{
     int gr=begin+row;
     #pragma unroll
     for(int h=0;h<B;++h)if(h<p)
       product-=V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h];
     W[p*N+gr]=product;
     lp=fmaf(V[p*N+gr],product,lp);
    }}
   }}
'''
        if source.count(old) != 1:
            raise RuntimeError("n320 tiled matvec block changed")
        source = source.replace(old, new, 1)
        replacement = None
    else:
        raise ValueError(mode)
    if replacement is not None:
        source = source.replace(anchor, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(mode: str | None):
    sub._e147_reduce320_kernel = (
        ORIGINAL_ACCESSOR
        if mode is None
        else lambda: candidate_kernel(mode)
    )
    try:
        yield
    finally:
        sub._e147_reduce320_kernel = ORIGINAL_ACCESSOR


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_projected(data):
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
        raise RuntimeError(f"projected capture count {len(captured)}")
    return captured[0]


@torch.no_grad()
def reduce_only(matrix, mode):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, 320), device=matrix.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    accessor = ORIGINAL_ACCESSOR if mode is None else lambda: candidate_kernel(mode)
    accessor().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def leaf(matrix, mode):
    with patched(mode):
        return sub.owned_eigh_n320(matrix)


def elapsed_wall(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    duration = (time.perf_counter() - begin) * 1.0e3
    del output
    return duration


def measure(function, repeats=16):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed_wall(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(functions, pairs=24):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = {name: [] for name in functions if name != "production"}
    names = tuple(functions)
    for pair_index in range(pairs):
        order = names if pair_index % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed_wall(functions[name])
            samples[name].append(local[name])
        for name in savings:
            savings[name].append(local["production"] - local[name])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": {
            name: statistics.median(values) for name, values in savings.items()
        },
        "wins": {
            name: sum(value > 0 for value in values)
            for name, values in savings.items()
        },
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")

    # Static work/occupancy ledger.
    n = 320
    tri = n * (n + 1) // 2
    shared = sub._E147_REDUCE320_SHARED_BYTES
    current_critical = sum(length / 2.0 for length in range(1, n))

    def group(length):
        if length <= 32:
            return 32
        if length <= 64:
            return 16
        if length <= 128:
            return 8
        if length <= 256:
            return 4
        return 2

    adaptive_critical = sum(
        length / group(length) for length in range(1, n)
    )
    theory = {
        "n": n,
        "triangular_floats": tri,
        "shared_bytes_per_cta": shared,
        "shared_kib_per_cta": shared / 1024.0,
        "batch_ctas": 331,
        "sm_count": 152,
        "minimum_waves": 3,
        "leading_flops_per_matrix": 4.0 * n**3 / 3.0,
        "current_matvec_critical_units": current_critical,
        "adaptive_matvec_critical_units": adaptive_critical,
        "matvec_critical_reduction_fraction": 1.0 - adaptive_critical / current_critical,
        "unchanged": [
            "B4 packet schedule",
            "FP32 reflector norms and coefficients",
            "all Householder checkpoints",
            "packed lower storage",
            "tridiagonal solve and replay",
        ],
    }

    data = mixed()
    projected = capture_projected(data)
    modes = (
        "g4",
        "adaptive",
        "tiled_g4",
        "tiled_g8",
        "tiled_g16",
        "tiled_g32",
    )
    for mode in modes:
        candidate_kernel(mode)
    torch.cuda.synchronize()

    reduced = {mode: reduce_only(projected, mode) for mode in (None, *modes)}
    torch.cuda.synchronize()
    production = reduced[None]
    numerical = {}
    for mode in modes:
        output = reduced[mode]
        numerical[mode] = {
            "saved_max_abs": float((production[0] - output[0]).abs().amax().item()),
            "diagonal_max_abs": float((production[1] - output[1]).abs().amax().item()),
            "off_max_abs": float((production[2] - output[2]).abs().amax().item()),
            "finite": bool(
                torch.isfinite(output[0]).all().item()
                and torch.isfinite(output[1]).all().item()
                and torch.isfinite(output[2]).all().item()
            ),
        }

    reducer_timing = {"production": measure(lambda: reduce_only(projected, None), 20)}
    for mode in modes:
        reducer_timing[mode] = measure(
            lambda mode=mode: reduce_only(projected, mode), 20
        )
    leaf_checks = {}
    parent_checks = {}
    safe_modes = []
    production_reduce_ms = reducer_timing["production"]["median_ms"]
    promising_modes = [
        mode
        for mode in modes
        if reducer_timing[mode]["median_ms"] <= production_reduce_ms - 0.30
    ]
    for mode in promising_modes:
        leaf_output = leaf(projected, mode)
        # The projected leaf is diagnostic; the complete parent owns the
        # final Newton correction and is the authoritative checker.
        leaf_checks[mode] = list(check_implementation(projected, leaf_output))
        del leaf_output
        output = parent(data, mode)
        parent_checks[mode] = list(check_implementation(data, output))
        del output
        if parent_checks[mode][0]:
            safe_modes.append(mode)

    parent_timing = None
    selected = None
    rotations = []
    if safe_modes:
        parent_timing = paired(
            {
                "production": lambda: parent(data, None),
                **{
                    mode: (lambda mode=mode: parent(data, mode))
                    for mode in safe_modes
                },
            },
            pairs=24,
        )
        selected = max(
            safe_modes,
            key=lambda mode: parent_timing["median_paired_saving_ms"][mode],
        )
        if (
            parent_timing["median_paired_saving_ms"][selected] >= 0.50
            and parent_timing["wins"][selected] >= 18
        ):
            for rotation in ROTATIONS:
                rotated = mixed(rotation)
                output = parent(rotated, selected)
                rotations.append(
                    {
                        "global_seed": rotation,
                        "checker": list(check_implementation(rotated, output)),
                    }
                )
                del rotated, output

    decision = bool(
        selected is not None
        and parent_timing["median_paired_saving_ms"][selected] >= 0.50
        and parent_timing["wins"][selected] >= 18
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"][0] for row in rotations)
    )
    result = {
        "experiment": "E997b adaptive n320 reducer matvec ownership",
        "submission_sha256": digest,
        "theory": theory,
        "numerical": numerical,
        "reducer_timing": reducer_timing,
        "promising_modes": promising_modes,
        "leaf_checks": leaf_checks,
        "parent_checks": parent_checks,
        "parent_timing": parent_timing,
        "selected": selected,
        "rotations": rotations,
        "decision": "PROMOTE_CANDIDATE" if decision else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
