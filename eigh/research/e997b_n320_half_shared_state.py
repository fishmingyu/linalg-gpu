"""E997b: two-resident n320 reducer via FP16 internal shared state.

Only the repeatedly-read packed A/V/W workspace is stored in FP16.  Norms,
coefficients, reductions, output tridiagonal, saved reflectors, solve, replay,
and returned factors remain FP32.  The workspace shrinks below half the GB200
per-SM shared-memory capacity, making a two-CTA residency schedule possible.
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
OUTPUT = ROOT / "results/e997b_n320_half_shared_state_e33fa851.json"
ORIGINAL_LEAF = sub.owned_eigh_n320
N = 320
B = 4
TRI = N * (N + 1) // 2
HALF_SHARED = (TRI + 2 * B * N) * 2 + (N + 32 + 2 * B) * 4


@lru_cache(maxsize=1)
def half_kernel():
    name = "e997b_reduce320_half_shared_state"
    source = sub._e147_reduce320_source()
    source = source.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <cuda_fp16.h>",
        1,
    )
    source = source.replace(sub._E147_REDUCE320_NAME, name)
    source = source.replace(
        "__launch_bounds__(1024,1)", "__launch_bounds__(1024,2)", 1
    )
    old = ''' extern __shared__ float sm[];
 float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;
 float*coeff_a=scratch+32,*coeff_b=coeff_a+B;'''
    new = ''' extern __shared__ unsigned char sm[];
 __half*a=(__half*)sm,*V=a+TRI,*W=V+B*N;
 float*xvec=(float*)(W+B*N),*scratch=xvec+N;
 float*coeff_a=scratch+32,*coeff_b=coeff_a+B;'''
    if source.count(old) != 1:
        raise RuntimeError("n320 shared layout anchor changed")
    source = source.replace(old, new, 1)
    # Make every mixed half/float expression explicit.  NVRTC otherwise sees
    # both the half arithmetic overload and the built-in float conversions.
    replacements = {
        "V[h*N+row]*W[h*N+col]+W[h*N+row]*V[h*N+col]":
            "__half2float(V[h*N+row])*__half2float(W[h*N+col])"
            "+__half2float(W[h*N+row])*__half2float(V[h*N+col])",
        "2.f*V[h*N+col]*W[h*N+col]":
            "2.f*__half2float(V[h*N+col])*__half2float(W[h*N+col])",
        "V[h*N+gr]*coeff_a[h]+W[h*N+gr]*coeff_b[h]":
            "__half2float(V[h*N+gr])*coeff_a[h]"
            "+__half2float(W[h*N+gr])*coeff_b[h]",
        "V[p*N+gr]*product": "__half2float(V[p*N+gr])*product",
        "W[p*N+gr]-projection*V[p*N+gr]":
            "__half2float(W[p*N+gr])-projection*__half2float(V[p*N+gr])",
        "V[h*N+gr]*W[h*N+gc]+W[h*N+gr]*V[h*N+gc]":
            "__half2float(V[h*N+gr])*__half2float(W[h*N+gc])"
            "+__half2float(W[h*N+gr])*__half2float(V[h*N+gc])",
    }
    for old_expression, new_expression in replacements.items():
        if old_expression not in source:
            raise RuntimeError(f"missing half expression: {old_expression}")
        source = source.replace(old_expression, new_expression)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce_only(matrix, half):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, N), device=matrix.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    kernel = half_kernel() if half else sub._e147_reduce320_kernel()
    kernel.launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=HALF_SHARED if half else sub._E147_REDUCE320_SHARED_BYTES,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def half_leaf(matrix):
    batch = matrix.shape[0]
    saved, diagonal, off, timers = reduce_only(matrix, True)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    return vectors, values


@contextmanager
def patched(enabled):
    sub.owned_eigh_n320 = half_leaf if enabled else ORIGINAL_LEAF
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_projected(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_LEAF(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    del output
    if len(captured) != 1:
        raise RuntimeError(f"projected capture count {len(captured)}")
    return captured[0]


def elapsed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    duration = (time.perf_counter() - begin) * 1.0e3
    del output
    return duration


def measure(function, repeats=20):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(data, pairs=24):
    functions = {
        "production": lambda: parent(data, False),
        "candidate": lambda: parent(data, True),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = mixed()
    projected = capture_projected(data)
    half_kernel()
    torch.cuda.synchronize()

    production_reduced = reduce_only(projected, False)
    candidate_reduced = reduce_only(projected, True)
    torch.cuda.synchronize()
    numerical = {
        "saved_max_abs": float(
            (production_reduced[0] - candidate_reduced[0]).abs().amax().item()
        ),
        "diagonal_max_abs": float(
            (production_reduced[1] - candidate_reduced[1]).abs().amax().item()
        ),
        "off_max_abs": float(
            (production_reduced[2] - candidate_reduced[2]).abs().amax().item()
        ),
        "finite": bool(
            torch.isfinite(candidate_reduced[0]).all().item()
            and torch.isfinite(candidate_reduced[1]).all().item()
            and torch.isfinite(candidate_reduced[2]).all().item()
        ),
    }
    reducer_timing = {
        "production": measure(lambda: reduce_only(projected, False)),
        "candidate": measure(lambda: reduce_only(projected, True)),
    }
    batch_scaling = {}
    for count in (76, 152, 228, 304, projected.shape[0]):
        local = projected[:count]
        batch_scaling[str(count)] = {
            "production": measure(
                lambda local=local: reduce_only(local, False), repeats=12
            ),
            "candidate": measure(
                lambda local=local: reduce_only(local, True), repeats=12
            ),
        }
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    del output
    parent_timing = None
    rotations = []
    if (
        checker[0]
        and reducer_timing["production"]["median_ms"]
        - reducer_timing["candidate"]["median_ms"] >= 0.40
    ):
        parent_timing = paired(data)
        if (
            parent_timing["median_paired_saving_ms"] >= 0.50
            and parent_timing["wins"] >= 18
        ):
            for rotation in (17, 5907):
                rotated = mixed(rotation)
                local = parent(rotated, True)
                rotations.append(
                    {
                        "global_seed": rotation,
                        "checker": list(check_implementation(rotated, local)),
                    }
                )
                del rotated, local
    decision = bool(
        parent_timing is not None
        and parent_timing["median_paired_saving_ms"] >= 0.50
        and parent_timing["wins"] >= 18
        and len(rotations) == 2
        and all(row["checker"][0] for row in rotations)
    )
    result = {
        "experiment": "E997b n320 FP16 internal shared state",
        "submission_sha256": digest,
        "theory": {
            "production_shared_bytes": sub._E147_REDUCE320_SHARED_BYTES,
            "candidate_shared_bytes": HALF_SHARED,
            "production_shared_kib": sub._E147_REDUCE320_SHARED_BYTES / 1024.0,
            "candidate_shared_kib": HALF_SHARED / 1024.0,
            "production_minimum_waves": 3,
            "candidate_ideal_minimum_waves": 2,
            "fp32_owned": [
                "norms",
                "coefficients",
                "dot accumulators",
                "saved reflectors",
                "tridiagonal",
                "solve/replay/output",
            ],
        },
        "numerical": numerical,
        "reducer_timing": reducer_timing,
        "batch_scaling": batch_scaling,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE_CANDIDATE" if decision else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
