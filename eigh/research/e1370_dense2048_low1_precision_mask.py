"""E1370: locate the minimum FP32 iteration mask for root-low1 inverse root."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1369_dense2048_low1_exact_gram_invsqrt as prior
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1370_dense2048_low1_precision_mask.json"


@torch.no_grad()
def masked_inverse_root(value, mask):
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        gram = value.mT @ value
        batch, rank, _ = gram.shape
        identity = torch.eye(rank, device=value.device).expand(batch, -1, -1)
        alpha = prior.ALPHA_SCALE * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        operator = gram / alpha[:, :, None]
        inverse = identity * prior.INITIAL_SQUARE**0.5
        for index, coefficient in enumerate(prior.COEFFICIENTS):
            torch.set_float32_matmul_precision(
                "highest" if mask & (1 << index) else "high"
            )
            inner = operator @ inverse
            error = torch.baddbmm(
                identity, inverse, inner, beta=1.0, alpha=-1.0
            )
            factor = torch.baddbmm(
                error, error, error, beta=0.5, alpha=coefficient
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            product = inverse @ factor
            inverse = torch.lerp(product, product.mT, 0.5)
        torch.set_float32_matmul_precision("high")
        inverse /= alpha.sqrt()[:, :, None]
        return value @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def timing(function, repeats=8):
    function(); torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    baseline, (checkpoint, kwargs) = prior.capture(data)
    identity = torch.eye(1024, device=checkpoint.device).expand(8, -1, -1)
    rows = []
    # Start with sparse masks, then denser masks.  Full-highest is retained as
    # the numerical reference; all-high was measured in E1369.
    masks = sorted(range(1, 32), key=lambda value: (value.bit_count(), value))
    for mask in masks:
        output = masked_inverse_root(checkpoint, mask)
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        error = output.mT @ output - identity
        torch.set_float32_matmul_precision(previous)
        row = {
            "mask": mask,
            "bits": [index for index in range(5) if mask & (1 << index)],
            "highest_steps": mask.bit_count(),
            "finite": bool(torch.isfinite(output).all().item()),
            "orth_scaled_fro_max": float(
                (error.norm(dim=(-2, -1)) / 1024**0.5).max()
            ),
            "orth_max_abs": float(error.abs().amax()),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    survivors = [
        row for row in rows
        if row["finite"] and row["orth_scaled_fro_max"] <= 0.001
    ]
    survivors.sort(
        key=lambda row: (row["highest_steps"], row["orth_scaled_fro_max"])
    )
    finalists = survivors[:3]
    production_timing = timing(lambda: prior.ORIGINAL_CQR(checkpoint, **kwargs))
    for row in finalists:
        row["timing"] = timing(
            lambda mask=row["mask"]: masked_inverse_root(checkpoint, mask), 10
        )
        row["stage_saving_ms"] = (
            production_timing["median_ms"] - row["timing"]["median_ms"]
        )
    best = max(finalists, key=lambda row: row["stage_saving_ms"]) if finalists else None
    result = {
        "experiment": "E1370 dense2048 low1 recurrence precision mask",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline)),
        "checkpoint_shape": list(checkpoint.shape),
        "production_timing": production_timing,
        "rows": rows,
        "finalists": finalists,
        "best": best,
        "kill_criteria": "stop if every <=0.001 mask is >= production CQR",
        "decision": (
            "CONTINUE_PARENT" if best and best["stage_saving_ms"] >= 0.20
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
