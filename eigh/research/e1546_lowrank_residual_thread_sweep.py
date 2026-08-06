"""E1546: ownership sweep for E1545's fused residual-score kernel."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e1544_mixed512_lowrank_residual_scores as harness
from research import e1545_lowrank_fused_residual_score as fused


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = fused.EXPECTED
OUTPUT = ROOT / "results/e1546_lowrank_residual_thread_sweep.json"


@functools.cache
def kernel(threads):
    name = f"e1546_lowrank_residual_score384_t{threads}"
    source = fused.SOURCE.replace(fused.NAME, name, 1)
    source = source.replace(
        "__launch_bounds__(256, 2)",
        f"__launch_bounds__({threads}, 2)",
        1,
    ).replace(
        "(int)blockIdx.y * 256 + (int)threadIdx.x",
        f"(int)blockIdx.y * {threads} + (int)threadIdx.x",
        1,
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def scores(vectors, products, threads):
    batch = vectors.shape[0]
    values = torch.empty((batch, 384), device=vectors.device)
    residual_scores = torch.empty_like(values)
    blocks = (384 + threads - 1) // threads
    kernel(threads).launch(
        (batch, blocks, 1),
        (threads, 1, 1),
        (vectors, products, values, residual_scores, batch),
    )
    return values, residual_scores


def elapsed(fn):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired_kernel(vectors, products, threads, pairs=40):
    for _ in range(5):
        fused.fused_scores(vectors, products); scores(vectors, products, threads)
    rows = []
    for index in range(pairs):
        order = ("base", "trial") if index % 2 == 0 else ("trial", "base")
        local = {}
        for label in order:
            local[label] = elapsed(
                (lambda: fused.fused_scores(vectors, products))
                if label == "base" else
                (lambda threads=threads: scores(vectors, products, threads))
            )
        rows.append(local)
    savings = [row["base"] - row["trial"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["trial"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def capture_operands(data):
    captured = {}
    original = fused.fused_scores

    def wrapper(vectors, products):
        captured["vectors"] = vectors.detach().clone()
        captured["products"] = products.detach().clone()
        return original(vectors, products)

    fused.fused_scores = wrapper
    harness.candidate = fused.candidate
    try:
        harness.parent(data, True)
        torch.cuda.synchronize()
    finally:
        fused.fused_scores = original
    return captured["vectors"], captured["products"]


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(observed)
    public = harness.mixed()
    vectors, products = capture_operands(public)
    result = {
        "experiment": "E1546 lowrank residual-score thread sweep",
        "submission_sha256": EXPECTED,
        "operand_shape": list(vectors.shape),
        "variants": {},
    }
    base_values, base_scores = fused.fused_scores(vectors, products)
    for threads in (128, 192, 256, 384):
        values, residual_scores = scores(vectors, products, threads)
        row = {
            "values_equal": bool(torch.equal(base_values, values)),
            "scores_equal": bool(torch.equal(base_scores, residual_scores)),
            "values_max_abs": float((base_values - values).abs().amax()),
            "scores_max_abs": float((base_scores - residual_scores).abs().amax()),
            "timing": paired_kernel(vectors, products, threads),
        }
        result["variants"][str(threads)] = row
        print(threads, row, flush=True)
    best = min(result["variants"], key=lambda key: result["variants"][key]["timing"]["candidate_median_ms"])
    result["best_threads"] = int(best)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
