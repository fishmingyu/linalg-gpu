"""E566: one-step iterative refinement around the fast TF32x1 n256 TRSM."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_TRSM = sub._e084_trsm256_tensor_strided
ORIGINAL_CANDIDATE = sub.nearrank1024_qr_candidate


@torch.no_grad()
def refined_trsm(matrix, lower, *, source_rows, source_columns, row_offset,
                 column_offset, rows, destination=None,
                 destination_column_offset=0, residual_precision="highest",
                 refinement_steps=1):
    # Keep the refinement self-contained.  The first solve writes to a
    # temporary because the residual still needs the original RHS view.
    first = ORIGINAL_TRSM(
        matrix, lower,
        source_rows=source_rows, source_columns=source_columns,
        row_offset=row_offset, column_offset=column_offset, rows=rows,
    )
    rhs = matrix[
        :, row_offset:row_offset + rows,
        column_offset:column_offset + 256,
    ]
    for _ in range(refinement_steps):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(residual_precision)
        residual = torch.baddbmm(rhs, first, lower.mT, beta=1.0, alpha=-1.0)
        torch.set_float32_matmul_precision(previous)
        correction = ORIGINAL_TRSM(
            residual, lower,
            source_rows=rows, source_columns=256,
            row_offset=0, column_offset=0, rows=rows,
        )
        first.add_(correction)
    if destination is None:
        return first
    destination[
        :, :, destination_column_offset:destination_column_offset + 256
    ] = first
    return destination[
        :, :, destination_column_offset:destination_column_offset + 256
    ]


@torch.no_grad()
def call(data, mode, residual_precision="highest", guarded=True,
         refinement_steps=1):
    calls = {"count": 0}

    def selected(matrix, **kwargs):
        index = calls["count"]
        calls["count"] += 1
        use_owned = mode == "both" or (mode == "second" and index == 1)
        return (
            sub._e084_cholesky_orthonormalize256(matrix, **kwargs)
            if use_owned else sub.cholesky_orthonormalize(matrix, **kwargs)
        )

    def candidate(matrix, **kwargs):
        kwargs["cholesky_fn"] = selected
        return ORIGINAL_CANDIDATE(matrix, **kwargs)

    def local_refined(*args, **kwargs):
        return refined_trsm(
            *args, residual_precision=residual_precision,
            refinement_steps=refinement_steps, **kwargs
        )

    original_trsm = sub._e084_trsm256_tensor_strided
    original_candidate = sub.nearrank1024_qr_candidate
    sub._e084_trsm256_tensor_strided = local_refined
    sub.nearrank1024_qr_candidate = candidate
    try:
        if guarded:
            return sub.custom_kernel(data)
        return sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )
    finally:
        sub.nearrank1024_qr_candidate = original_candidate
        sub._e084_trsm256_tensor_strided = original_trsm


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    functions = {"production": lambda: sub.custom_kernel(data)}
    for precision in ("high", "highest"):
        for mode in ("second", "both"):
            name = f"{mode}_{precision}"
            functions[name] = lambda m=mode, p=precision: call(data, m, p)
    for function in functions.values(): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}; outputs = {}
    order = tuple(functions)
    for repeat in range(12):
        sequence = order if repeat % 2 == 0 else tuple(reversed(order))
        for name in sequence:
            clear_l2_cache(); start=torch.cuda.Event(True); end=torch.cuda.Event(True)
            start.record(); outputs[name]=functions[name](); end.record(); end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name in functions:
        print(name, statistics.median(samples[name]), samples[name], check_implementation(data, outputs[name]), flush=True)


if __name__ == "__main__": main()
