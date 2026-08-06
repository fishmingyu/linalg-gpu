"""E823: numerical-domain screen for a packed-half E549 chase.

This experiment keeps all reflector construction and reductions in FP32 but
rounds similarity-update stores to FP16.  It answers whether a later half2
storage rewrite is numerically admissible before investing in that kernel.
The active submission is patched only in process.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e823_e549_half_rounding_domain.json"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def name(mode: str) -> str:
    return f"e823_e549_half_round_{mode}"


def rounded_source(mode: str) -> str:
    source = quad.safe_source(name(mode), quad=True)
    source = source.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <cuda_fp16.h>",
        1,
    )
    marker = "static __device__ __forceinline__ float warp_sum(float value) {"
    helper = "static __device__ __forceinline__ float qhalf(float value) { return __half2float(__float2half_rn(value)); }\n\n"
    if source.count(marker) != 1:
        raise RuntimeError("warp helper anchor changed")
    source = source.replace(marker, helper + marker, 1)

    # Prefix, tail, and the two stored orientations of every cross tile use
    # the common local variable ``updated``.  They are the dominant global
    # traffic and the data consumed by the following reflector chain.
    count = source.count("= updated;")
    if count != 6:
        raise RuntimeError(f"expected six off-diagonal stores, got {count}")
    source = source.replace("= updated;", "= qhalf(updated);")

    if mode == "all":
        old = """                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        -= w_row * vectors[block][j] + u_row * w_j;
"""
        new = """                    const long long address = matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j;
                    matrices[address] = qhalf(matrices[address]
                        - w_row * vectors[block][j] - u_row * w_j);
"""
        if source.count(old) != 1:
            raise RuntimeError("diagonal update anchor changed")
        source = source.replace(old, new, 1)
    elif mode != "offdiag":
        raise ValueError(mode)
    return source


_KERNELS = {}


def kernel(mode: str):
    if mode not in _KERNELS:
        _KERNELS[mode] = sub.CUDAKernel(
            sub._fast_nvrtc_compile(rounded_source(mode), name(mode)), name(mode)
        )
    return _KERNELS[mode]


@torch.no_grad()
def rounded_chase(matrix: torch.Tensor, mode: str):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    kernel(mode).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextlib.contextmanager
def patched(mode: str | None):
    sub._e549_band32_to_tridiagonal_n1024 = (
        ORIGINAL_CHASE if mode is None
        else lambda matrix: rounded_chase(matrix, mode)
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, mode):
    with patched(mode): return sub.custom_kernel(matrix)


@torch.no_grad()
def common_band(matrix):
    mask = quad.exact_mask(matrix)
    exact = matrix[mask].contiguous()
    return quad.common_band(exact)[0]


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    matrix = matrix_for(); band = common_band(matrix)
    production = ORIGINAL_CHASE(band)
    rows = {}
    for mode in ("offdiag", "all"):
        candidate = rounded_chase(band, mode)
        stage = {
            "tridiagonal_max_abs": float((production[0]-candidate[0]).abs().amax().item()),
            "reflector_max_abs": float((production[1]-candidate[1]).abs().amax().item()),
            "candidate_finite": bool(torch.isfinite(candidate[0]).all().item() and torch.isfinite(candidate[1]).all().item()),
        }
        checker = list(check_implementation(matrix, parent(matrix, mode)))
        rows[mode] = {"stage": stage, "actual_checker": checker, "rotations": []}
        print(mode, rows[mode], flush=True)
        if checker[0]:
            for rotation in (17,5907,99173,20260703,271828,314159):
                local = matrix_for(rotation)
                local_checker = list(check_implementation(local, parent(local, mode)))
                rows[mode]["rotations"].append({"rotation":rotation,"checker":local_checker})
                print(mode, rotation, local_checker, flush=True)
                if not local_checker[0]: break
    result={"experiment":"E823 E549 FP16 update-store domain","submission_sha256":EXPECTED_HASH,
            "band_shape":list(band.shape),"rows":rows,
            "submission_sha256_at_finish":source_hash(),"submission_modified":False}
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n"); print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
