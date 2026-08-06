"""E1717: apply analytic Householder normalization to both n512 B32 chases."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1670_b32_reader_scoped_acquire as bench


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "0a9d4ec227aeb9e8b7c48c2510de155ec9aadd19096c6f999e69d3053838cf9c"
OUTPUT = ROOT / "results/e1717_n512_b32_analytic_norm.json"
ORIGINAL_E214 = sub._e214_n512_cluster8_kernel
ORIGINAL_E1214 = sub._e1214_n512_lower_kernel


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def analytic_source(source, old_name, name):
    source = source.replace(old_name, name, 1)
    pairs = ((
'''            float norm2 = warp_sum(x0 * x0 + x1 * x1);
            float alpha = lane == 0
                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x0 -= alpha;
            norm2 = warp_sum(x0 * x0 + x1 * x1);
            float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                ? rsqrtf(norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);''',
'''            const float norm2 = warp_sum(x0 * x0 + x1 * x1);
            const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;
            float alpha = lane == 0
                ? (x0 >= 0.0f ? -norm : norm) : 0.0f;
            const float reflector_norm2 = lane == 0
                ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x0 -= alpha;
            float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f
                ? rsqrtf(reflector_norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''),(
'''                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);''',
'''                const float norm2 = warp_sum(x0 * x0 + x1 * x1);
                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -norm : norm) : 0.0f;
                const float reflector_norm2 = lane == 0
                    ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f
                    ? rsqrtf(reflector_norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''))
    for old, new in pairs:
        if source.count(old) != 1:
            raise RuntimeError(f"n512 analytic anchor count {source.count(old)}")
        source = source.replace(old, new)
    return source


@functools.cache
def e214_kernel():
    name = "e1717_n512_cluster8_analytic_norm"
    source = analytic_source(
        sub._e214_n512_cluster8_source(), sub._E214_N512_CLUSTER8_NAME, name
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.cache
def e1214_kernel():
    name = "e1717_n512_lower_analytic_norm"
    source = analytic_source(
        sub._e1214_n512_lower_source(), sub._E1214_N512_LOWER_NAME, name
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(candidate):
    sub._e214_n512_cluster8_kernel = e214_kernel if candidate else ORIGINAL_E214
    sub._e1214_n512_lower_kernel = e1214_kernel if candidate else ORIGINAL_E1214
    try:
        yield
    finally:
        sub._e214_n512_cluster8_kernel = ORIGINAL_E214
        sub._e1214_n512_lower_kernel = ORIGINAL_E1214


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def data_for(batch, cond, case, seed):
    return generate_input(batch, 512, cond, benchmark_input_seed(seed), case)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    specs = (
        (640, 2, "dense", 1029),
        (640, 2, "mixed", 770001),
        (640, 0, "lapack_dense_even_spectrum", 780001),
    )
    rows = []
    for batch, cond, case, seed in specs:
        data = data_for(batch, cond, case, seed)
        checker = list(check_implementation(data, parent(data, True)))
        timing = None
        if checker[0]:
            timing = bench.paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                pairs=32,
            )
        row = {"case": case, "checker": checker, "parent_ab": timing}
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {
        "experiment": "E1717 n512 B32 analytic norm",
        "submission_sha256": digest(),
        "rows": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
