"""E1372: per-GEMM precision attribution for root-low1 inverse root."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1369_dense2048_low1_exact_gram_invsqrt as prior


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1372_dense2048_low1_operation_precision.json"


@torch.no_grad()
def operation_mask_inverse(value, selected):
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
        ordinal = 0
        for coefficient in prior.COEFFICIENTS:
            torch.set_float32_matmul_precision(
                "highest" if ordinal in selected else "high"
            )
            inner = operator @ inverse
            ordinal += 1
            torch.set_float32_matmul_precision(
                "highest" if ordinal in selected else "high"
            )
            product = inverse @ inner
            ordinal += 1
            error = identity - product
            torch.set_float32_matmul_precision(
                "highest" if ordinal in selected else "high"
            )
            square = error @ error
            ordinal += 1
            factor = 0.5 * error + coefficient * square
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            torch.set_float32_matmul_precision(
                "highest" if ordinal in selected else "high"
            )
            inverse = inverse @ factor
            ordinal += 1
            inverse = torch.lerp(inverse, inverse.mT, 0.5)
        inverse /= alpha.sqrt()[:, :, None]
        torch.set_float32_matmul_precision(
            "highest" if 20 in selected else "high"
        )
        return value @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


def quality(value, identity, selected):
    output = operation_mask_inverse(value, selected)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    error = output.mT @ output - identity
    torch.set_float32_matmul_precision(previous)
    return {
        "selected": sorted(selected),
        "count": len(selected),
        "finite": bool(torch.isfinite(output).all().item()),
        "orth_scaled_fro_max": float(
            (error.norm(dim=(-2, -1)) / 1024**0.5).max()
        ),
        "orth_max_abs": float(error.abs().amax()),
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    baseline, (checkpoint, _) = prior.capture(data)
    identity = torch.eye(1024, device=checkpoint.device).expand(8, -1, -1)
    base = quality(checkpoint, identity, set())
    singles = []
    for operation in range(21):
        row = quality(checkpoint, identity, {operation})
        row["operation"] = operation
        row["improvement"] = base["orth_scaled_fro_max"] - row["orth_scaled_fro_max"]
        singles.append(row)
        print(json.dumps(row), flush=True)

    selected = set()
    greedy = []
    current = base
    for _ in range(10):
        candidates = []
        for operation in range(21):
            if operation in selected:
                continue
            row = quality(checkpoint, identity, selected | {operation})
            row["added"] = operation
            candidates.append(row)
        best = min(candidates, key=lambda row: row["orth_scaled_fro_max"])
        selected.add(best["added"])
        best["improvement_from_previous"] = (
            current["orth_scaled_fro_max"] - best["orth_scaled_fro_max"]
        )
        greedy.append(best)
        current = best
        print("GREEDY", json.dumps(best), flush=True)
        if best["orth_scaled_fro_max"] <= 0.001:
            break

    result = {
        "experiment": "E1372 dense2048 low1 per-operation precision",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline)),
        "all_high_quality": base,
        "operation_map": {
            "0_mod_4": "operator@inverse",
            "1_mod_4": "inverse@inner",
            "2_mod_4": "error@error",
            "3_mod_4": "inverse@factor",
            "20": "tall value@inverse apply",
        },
        "singles": singles,
        "greedy": greedy,
        "selected": sorted(selected),
        "decision": (
            "CONTINUE_FAST_COMPENSATED"
            if current["orth_scaled_fro_max"] <= 0.001 and len(selected) <= 5
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
