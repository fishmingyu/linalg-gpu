"""E1565: TF32 products/Gram in the fixed dense1024 certificate."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1565_dense1024_certificate_tf32.json"
ORIGINAL = sub._e1242_certify_dense1024_output
RISK_COUNTS = []


@torch.no_grad()
def CANDIDATE(data, vectors, values, windows, matrix_scale):
    batch, n, _ = data.shape
    chunks = []
    for numerator, denominator, left, right in windows:
        center = numerator * n // denominator
        chunks.append(torch.arange(max(0, center + left), min(n, center + right), device=data.device))
    indices = torch.cat(chunks)
    selected_vectors = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    selected_count = selected_vectors.shape[-1]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4, n), device=data.device)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device)
        sub._e668_certificate_partial_reduction_kernel[(batch, sub.triton.cdiv(selected_count, 8))](
            data, selected_vectors, selected_values, products, gram, values, workspace,
            selected_count=selected_count, n=n, block_cols=8, supplied_scale=True,
            num_warps=8, num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        sub._e668_certificate_final_reduction_kernel[(batch,)](
            workspace, values, matrix_scale, safe, scores,
            matrix_scale_stride=matrix_scale.stride(0), supplied_scale=True,
            selected_count=selected_count,
            eigen_limit=0.90 * 200.0 * float(n) * eps,
            ordering_limit=0.90 * 100.0 * float(n) * eps,
            n=n, num_warps=8, num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    risk = ~safe
    risk_count = int(risk.sum().item())
    RISK_COUNTS.append(risk_count)
    if risk_count == 0:
        return vectors, values
    repaired_vectors, repaired_values = ORIGINAL(
        data[risk].contiguous(), vectors[risk].contiguous(), values[risk].contiguous(),
        windows, matrix_scale[risk].contiguous(),
    )
    output_vectors = vectors.clone(); output_values = values.clone()
    output_vectors[risk] = repaired_vectors; output_values[risk] = repaired_values
    return output_vectors, output_values


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(enabled):
    sub._e1242_certify_dense1024_output = CANDIDATE if enabled else ORIGINAL
    try: yield
    finally: sub._e1242_certify_dense1024_output = ORIGINAL


def matrix(rotation=None, cond=2):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, cond, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled): return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, enabled):
    calls = []
    original = torch.linalg.eigh
    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape)); return original(matrix, *args, **kwargs)
    torch.linalg.eigh = tracked
    try: output = parent(data, enabled); torch.cuda.synchronize()
    finally: torch.linalg.eigh = original
    return output, calls


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs=40):
    for _ in range(5): a(); b()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if not index & 1 else (("b", b), ("a", a))
        local = {name: elapsed(fn) for name, fn in order}
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {"base_median_ms": statistics.median(aa), "candidate_median_ms": statistics.median(bb),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs}


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    actual = matrix(); checks = []
    specs = [(2, rotation) for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 42, 123)]
    specs += [(cond, rotation) for cond in (1, 4) for rotation in (None, 17, 5907)]
    for cond, rotation in specs:
        data = actual if cond == 2 and rotation is None else matrix(rotation, cond)
        base, base_calls = audited(data, False); candidate, calls = audited(data, True)
        row = {"cond": cond, "rotation": rotation,
               "base_checker": list(check_implementation(data, base)),
               "candidate_checker": list(check_implementation(data, candidate)),
               "base_exact_calls": base_calls, "candidate_exact_calls": calls,
               "q_equal": bool(torch.equal(base[0], candidate[0])),
               "l_equal": bool(torch.equal(base[1], candidate[1])),
               "screen_risk_count": RISK_COUNTS[-1]}
        checks.append(row); print(row, flush=True); del data, base, candidate
        if not row["candidate_checker"][0] or base_calls != calls: break
    safe = len(checks) == len(specs) and all(row["candidate_checker"][0] and row["base_exact_calls"] == row["candidate_exact_calls"] for row in checks)
    timing = paired(lambda: parent(actual, False), lambda: parent(actual, True)) if safe else None
    result = {"experiment": "E1565 dense1024 certificate TF32", "submission_sha256": EXPECTED,
              "checks": checks, "timing": timing, "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(timing, flush=True)


if __name__ == "__main__": main()
