"""E1065: overlap independent CQR512 L10 and Y0 solves with PDL.

The numerical DAG is unchanged.  Once L00 exists, the factor-side solve
L10 = G10 L00^-T and the RHS-side solve Y0 = X0 L00^-T are independent.
The L10 grid releases its dependent launch at entry and Y0 is submitted with
programmatic serialization on the default CUDA queue.  All later Schur,
POTRF, residual, and Y1 operations retain production ordering and kernels.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1065_cqr512_l10_y0_pdl.json"
ORIGINAL = sub._e084_cholesky_orthonormalize512
NAME = "e1065_right_trsm256_l10_pdl_producer"


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def producer_kernel(rows: int = 32):
    name = f"{NAME}_r{rows}"
    source = sub._E084_SIMT_TRSM256_SOURCE.replace(
        "right_trsm256_strided_panel32_rows32", name
    )
    source = source.replace(
        "    constexpr int ROWS = 32;", f"    constexpr int ROWS = {rows};"
    )
    anchor = "    if (matrix_id >= batch) return;\n"
    replacement = anchor + (
        '    if (tid == 0) asm volatile('
        '"griddepcontrol.launch_dependents;":::);\n'
    )
    if source.count(anchor) != 1:
        raise RuntimeError("SIMT TRSM entry anchor changed")
    source = source.replace(anchor, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def cqr_candidate(
    matrix: torch.Tensor,
    *,
    passes: int = 2,
    ridge: float = 1.0e-5,
    final_ridge: float = 1.0e-8,
    gram_precision: str = "highest",
    producer_rows: int = 32,
    **_,
) -> torch.Tensor:
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        l00 = sub._e084_potrf256_strided(
            gram,
            scale,
            leading_dimension=512,
            row_offset=0,
            column_offset=0,
            ridge=pass_ridge,
        )

        batch, rows, _ = result.shape
        l10 = torch.empty((batch, 256, 256), device=result.device)
        output = torch.empty((batch, rows, 512), device=result.device)
        producer_kernel(producer_rows).launch(
            (batch, (256 + producer_rows - 1) // producer_rows, 1),
            (256, 1, 1),
            (gram, l00, l10, batch, 512, 512, 256, 0, 256),
            shared_mem=256 * producer_rows * 4,
        )
        sub._e084_cholesky_kernel(
            "right_trsm256_wmma_tf32x1_w4"
        ).launch_pdl(
            (batch, (rows + 31) // 32, 1),
            (128, 1, 1),
            (
                result,
                l00,
                output,
                batch,
                rows,
                512,
                0,
                0,
                rows,
                512,
                0,
            ),
            shared_mem=sub._E084_TENSOR_TRSM256_SHARED,
        )
        y0 = output[:, :, :256]

        schur = torch.baddbmm(
            gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0
        )
        l11 = sub._e084_potrf256_strided(
            schur,
            scale,
            leading_dimension=256,
            row_offset=0,
            column_offset=0,
            ridge=pass_ridge,
        )
        residual = torch.baddbmm(
            result[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
        )
        sub._e084_trsm256_tensor_strided(
            residual,
            l11,
            source_rows=rows,
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=256,
        )
        result = output
    return result


@contextmanager
def patched(candidate: bool):
    sub._e084_cholesky_orthonormalize512 = cqr_candidate if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    value = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del value
    return milliseconds


def paired(old, new, pairs=24):
    old(); new(); new(); old(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        rows.append(row)
    savings = [row["old"] - row["new"] for row in rows]
    return {
        "old_median_ms": statistics.median(row["old"] for row in rows),
        "new_median_ms": statistics.median(row["new"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    captured = None
    captured_kwargs = None

    def capture(value, **kwargs):
        nonlocal captured, captured_kwargs
        if captured is None:
            captured = value.detach().clone()
            captured_kwargs = dict(kwargs)
        return ORIGINAL(value, **kwargs)

    sub._e084_cholesky_orthonormalize512 = capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL
    baseline_checker = list(check_implementation(data, baseline))
    del baseline
    if captured is None:
        raise RuntimeError("CQR512 call not captured")

    reference = ORIGINAL(captured, **captured_kwargs)
    candidate = cqr_candidate(captured, **captured_kwargs)
    stage = paired(
        lambda: ORIGINAL(captured, **captured_kwargs),
        lambda: cqr_candidate(captured, **captured_kwargs),
    )

    def parent(candidate_enabled):
        with patched(candidate_enabled):
            return sub.custom_kernel(data)

    candidate_parent = parent(True)
    result = {
        "experiment": "E1065 CQR512 independent L10/Y0 PDL overlap",
        "submission_sha256": EXPECTED,
        "baseline_checker": baseline_checker,
        "stage_max_abs": float((reference - candidate).abs().amax()),
        "stage_bitwise_equal": bool(torch.equal(reference, candidate)),
        "stage": stage,
        "parent_checker": list(check_implementation(data, candidate_parent)),
        "parent": paired(lambda: parent(False), lambda: parent(True)),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
