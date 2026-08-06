"""E1571: run two independent n32 Jacobi problems in one 1024-thread CTA."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import statistics
from pathlib import Path

import torch

import reference
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1571_n32_dual_matrix_cta.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
NAME = "e1571_n32_dual_matrix_cta"
ORIGINAL = sub._small_jacobi_eigh
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    source = sub._N32_WARP_PAIR_SOURCE
    source = source.replace(
        'extern "C" __global__ __launch_bounds__(512, 1)',
        '''__device__ __forceinline__ void e1571_pair_barrier(int group) {
  if (group == 0)
    asm volatile("bar.sync 1, 512;" ::: "memory");
  else
    asm volatile("bar.sync 2, 512;" ::: "memory");
}
extern "C" __global__ __launch_bounds__(1024, 1)''',
        1,
    )
    source = source.replace("n32_warp_pair_jacobi", NAME, 1)
    source = source.replace(
        "  const int matrix_id = blockIdx.x;\n  const int tid = threadIdx.x;",
        "  const int group = threadIdx.x >> 9;\n"
        "  const int matrix_id = blockIdx.x * 2 + group;\n"
        "  const int tid = threadIdx.x & 511;",
        1,
    )
    source = source.replace(
        "  __shared__ float a[N * PITCH];\n"
        "  __shared__ float q[N * PITCH];\n"
        "  __shared__ int permutation[N];\n"
        "  __shared__ int converged;",
        "  __shared__ float a_store[2 * N * PITCH];\n"
        "  __shared__ float q_store[2 * N * PITCH];\n"
        "  __shared__ int permutation_store[2 * N];\n"
        "  __shared__ int converged_store[2];\n"
        "  float* a = a_store + group * N * PITCH;\n"
        "  float* q = q_store + group * N * PITCH;\n"
        "  int* permutation = permutation_store + group * N;\n"
        "  int& converged = converged_store[group];",
        1,
    )
    source = source.replace("__syncthreads();", "e1571_pair_barrier(group);")
    source = source.replace(
        "round_id < 31", "round_id < (sweep == 5 ? 12 : 31)", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def candidate(data):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=torch.float32)
    kernel().launch(
        ((data.shape[0] + 1) // 2, 1, 1),
        (1024, 1, 1),
        (data, vectors, values, data.shape[0]),
    )
    return vectors, values


@contextlib.contextmanager
def patched(use_candidate):
    sub._small_jacobi_eigh = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._small_jacobi_eigh = ORIGINAL


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


def elapsed(data, use_candidate):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = parent(data, use_candidate); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=256):
    for selected in (False, True, True, False):
        output = parent(data, selected); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        local = {}
        for selected in order:
            label = "candidate" if selected else "production"
            local[label] = elapsed(data, selected)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def specifications():
    specs = []
    for declared in (43214, 53124):
        specs.append((f"dense_seed_{declared}", 1, declared, "dense"))
        for rotation in ROTATIONS:
            specs.append((f"dense_seed_{declared}_rot_{rotation}", 1, _combine(declared, rotation), "dense"))
    common = (
        ("dense", 1), ("dense", 2), ("dense", 4), ("spectrum", 4),
        ("psd", 2), ("rankdef", 0), ("nearrank", 0), ("repeated", 0),
        ("clustered", 0), ("diagonal", 0), ("band", 0), ("rowscale", 0),
        ("mixed", 2),
    )
    for case_index, (case, cond) in enumerate(common):
        for seed in (116000 + case_index, 216000 + case_index):
            specs.append((f"{case}_cond{cond}_seed{seed}", cond, seed, case))
    for case_index, case in enumerate(sorted(reference._LAPACK_CASE_TYPES)):
        specs.append((f"{case}_seed{316000 + case_index}", 0, 316000 + case_index, case))
    return specs


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(20, 32, 1, benchmark_input_seed(43214), "dense")
    production = parent(data, False)
    trial = parent(data, True)
    max_q = float((production[0] - trial[0]).abs().amax())
    max_l = float((production[1] - trial[1]).abs().amax())
    result = {
        "experiment": "E1571 dual-matrix CTA n32 Jacobi",
        "source_sha256": EXPECTED,
        "production_checker": list(check_implementation(data, production)),
        "candidate_checker": list(check_implementation(data, trial)),
        "max_q_difference": max_q,
        "max_l_difference": max_l,
        "timing": paired(data),
        "checks": [],
    }
    if result["candidate_checker"][0] and result["timing"]["candidate_median_ms"] < result["timing"]["production_median_ms"]:
        for label, cond, seed, case in specifications():
            local = generate_input(20, 32, cond, benchmark_input_seed(seed), case)
            output = parent(local, True)
            result["checks"].append({
                "label": label,
                "checker": list(check_implementation(local, output)),
                "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
            })
            del local, output
    result["promote"] = bool(
        len(result["checks"]) == len(specifications())
        and all(row["checker"][0] and row["finite"] for row in result["checks"])
        and result["timing"]["candidate_median_ms"] <= 0.95 * result["timing"]["production_median_ms"]
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
