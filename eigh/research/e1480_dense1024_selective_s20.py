"""E1480: 19 Sturm steps plus a selective 20th step for unresolved pairs.

The s19 screen exposed one concrete failure mode: two adjacent eigenvalues can
land on the same bisection midpoint, after which adjacent MGS annihilates one
of the nearly identical inverse-iteration vectors.  Keep the s19 common path,
exchange preliminary midpoints inside the CTA, and run the twentieth Sturm
count only for eigenvalues whose adjacent midpoint gap is no larger than a
small multiple of the retained interval width.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1480_dense1024_selective_s20.json"
ORIGINAL = sub._e743_dense1024_solve256_kernel
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_CERT = sub._certify_eigh_output


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def selective_source(width_factor: float) -> tuple[str, str]:
    tag = str(width_factor).replace(".", "p")
    factor_literal = f"{width_factor:.9g}"
    if "." not in factor_literal and "e" not in factor_literal:
        factor_literal += ".0"
    name = f"e1480_dense1024_twisted256_selective_{tag}"
    source = sub._e208_solve256_source()
    source = source.replace(sub._E208_SOLVE256_NAME, name, 1)
    source = source.replace("step < 26", "step < 19", 1)
    source = source.replace(
        "    __shared__ float bounds[2];",
        "    __shared__ float bounds[2];\n"
        "    __shared__ float preliminary[N];",
        1,
    )
    anchor = "    const float lambda = 0.5f * (lower + upper);"
    replacement = f"""    preliminary[eigen] = 0.5f * (lower + upper);
    __syncthreads();
    const float interval_width = upper - lower;
    bool unresolved = false;
    if (eigen > 0) {{
        const float gap = fabsf(preliminary[eigen]
            - preliminary[eigen - 1]);
        unresolved |= gap <= {factor_literal}f * interval_width;
    }}
    if (eigen + 1 < N) {{
        const float gap = fabsf(preliminary[eigen + 1]
            - preliminary[eigen]);
        unresolved |= gap <= {factor_literal}f * interval_width;
    }}
    if (unresolved) {{
        const float shift = 0.5f * (lower + upper);
        float conditional_pivot = diagonal[0] - shift;
        int conditional_count = conditional_pivot < 0.0f;
        #pragma unroll 1
        for (int row = 1; row < N; ++row) {{
            if (fabsf(conditional_pivot) < 1.0e-12f)
                conditional_pivot = copysignf(
                    1.0e-12f,
                    conditional_pivot == 0.0f ? -1.0f : conditional_pivot);
            conditional_pivot = diagonal[row] - shift
                - off[row - 1] * off[row - 1] / conditional_pivot;
            conditional_count += conditional_pivot < 0.0f;
        }}
        if (conditional_count <= eigen) lower = shift;
        else upper = shift;
    }}
    const float lambda = 0.5f * (lower + upper);"""
    if source.count(anchor) != 1:
        raise RuntimeError("lambda anchor mismatch")
    source = source.replace(anchor, replacement, 1)
    return name, source


@lru_cache(maxsize=None)
def kernel(width_factor: float):
    name, source = selective_source(width_factor)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(width_factor: float):
    sub._e743_dense1024_solve256_kernel = lambda: kernel(width_factor)
    try:
        yield
    finally:
        sub._e743_dense1024_solve256_kernel = ORIGINAL


def masks(row):
    return (
        row["certificate_calls"],
        row["certificate_repair_indices"],
        row["outside_certificate_exact_indices"],
    )


def matrix_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "dense")


def row_keys(matrix):
    values = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(x) for x in row) for row in values.cpu().tolist()]


@torch.no_grad()
def audited_parent(data):
    keys = row_keys(data)
    index = {key: i for i, key in enumerate(keys)}
    certificate, outside = [], []
    state = {"inside": False, "calls": 0}

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            (certificate if state["inside"] else outside).extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def cert(*args, **kwargs):
        state["calls"] += 1
        old = state["inside"]
        state["inside"] = True
        try:
            return ORIGINAL_CERT(*args, **kwargs)
        finally:
            state["inside"] = old

    torch.linalg.eigh = eigh
    sub._certify_eigh_output = cert
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._certify_eigh_output = ORIGINAL_CERT
        torch.linalg.eigh = ORIGINAL_EIGH
    checker = list(check_implementation(data, output))
    finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
    return {
        "checker": checker,
        "strict": checker[0],
        "finite": finite,
        "certificate_calls": state["calls"],
        "certificate_repair_indices": sorted({index[key] for key in certificate}),
        "outside_certificate_exact_indices": sorted({index[key] for key in outside}),
    }


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    rotations = (None, 5907, 17, 99173, 20260703, 3, 42, 123)
    matrices = {rotation: matrix_for(rotation) for rotation in rotations}
    production = {
        rotation: audited_parent(matrices[rotation]) for rotation in rotations
    }
    rows = []
    # A factor below 64 repaired the exact collision but still caused a
    # certificate repair on rotation 99173.  Screen the first robust boundary
    # and two wider controls; the all-thread limit is the production s20 path.
    for width_factor in (64.0, 128.0, 256.0):
        checks = []
        safe = True
        with patched(width_factor):
            for rotation in rotations:
                row = audited_parent(matrices[rotation])
                parity = masks(row) == masks(production[rotation])
                ok = row["strict"] and row["finite"] and parity
                safe &= bool(ok)
                checks.append(
                    {
                        "rotation": rotation,
                        "audit": row,
                        "mask_parity": parity,
                        "safe": ok,
                    }
                )
                if not ok:
                    break
            samples = (
                [elapsed(lambda: sub.custom_kernel(matrices[None])) for _ in range(20)]
                if safe
                else []
            )
        result = {
            "width_factor": width_factor,
            "checks": checks,
            "safe": safe,
            "samples_ms": samples,
            "median_ms": statistics.median(samples) if samples else None,
        }
        rows.append(result)
        print(json.dumps(result, indent=2), flush=True)
    baseline = [elapsed(lambda: sub.custom_kernel(matrices[None])) for _ in range(20)]
    OUTPUT.write_text(
        json.dumps(
            {
                "experiment": "E1480 selective twentieth Sturm step",
                "submission_sha256": EXPECTED,
                "baseline_samples_ms": baseline,
                "baseline_median_ms": statistics.median(baseline),
                "variants": rows,
                "submission_sha256_at_finish": digest(),
                "submission_modified": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
