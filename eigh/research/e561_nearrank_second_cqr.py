"""E561: ablate/replace nearrank1024's second null-space CQR."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_CANDIDATE = sub.nearrank1024_qr_candidate
ORIGINAL_CQR = sub.cholesky_orthonormalize


def scheduled_cqr(mode: str):
    calls = {"count": 0}

    def apply(matrix, **kwargs):
        call = calls["count"]
        calls["count"] += 1
        if call == 0:
            return ORIGINAL_CQR(matrix, **kwargs)
        if mode == "project_only":
            return matrix
        if mode == "project_normalize":
            return matrix / torch.linalg.vector_norm(
                matrix, dim=1, keepdim=True
            ).clamp_min(1.0e-20)
        if mode.startswith("project_newton"):
            result = matrix
            steps = int(mode.removeprefix("project_newton"))
            for _ in range(steps):
                gram = result.mT @ result
                gram.mul_(-0.5)
                gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                result = result @ gram
            return result
        raise ValueError(mode)

    return apply


def make_candidate(mode: str):
    def candidate(matrix, **kwargs):
        kwargs["cholesky_fn"] = scheduled_cqr(mode)
        return ORIGINAL_CANDIDATE(matrix, **kwargs)

    return candidate


CANDIDATES = {
    mode: make_candidate(mode)
    for mode in (
        "project_only",
        "project_normalize",
        "project_newton1",
        "project_newton2",
        "project_newton3",
        "project_newton4",
    )
}


@torch.no_grad()
def call(data, candidate=None, guarded=True):
    if candidate is None:
        return sub.custom_kernel(data) if guarded else sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )
    original = sub.nearrank1024_qr_candidate
    sub.nearrank1024_qr_candidate = candidate
    try:
        return sub.custom_kernel(data) if guarded else sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )
    finally:
        sub.nearrank1024_qr_candidate = original


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    for name, candidate in CANDIDATES.items():
        try:
            output = call(data, candidate, guarded=False)
            torch.cuda.synchronize()
            print(name, "raw", check_implementation(data, output), flush=True)
        except Exception as error:
            torch.cuda.synchronize()
            print(name, "raw ERROR", repr(error), flush=True)

    functions = {"base": lambda: call(data)}
    functions.update({name: lambda fn=fn: call(data, fn) for name, fn in CANDIDATES.items()})
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    outputs = {}
    order = tuple(functions)
    for repeat in range(10):
        sequence = order if repeat % 2 == 0 else tuple(reversed(order))
        for name in sequence:
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            outputs[name] = functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name in functions:
        print(
            name,
            "median", statistics.median(samples[name]),
            "samples", samples[name],
            "guarded", check_implementation(data, outputs[name]),
            flush=True,
        )


if __name__ == "__main__":
    main()
