"""Screen the current dense1024 recursion as an exact31 bypass.

This is a read-only experiment.  It applies the production dense1024 solver
directly to every profile currently routed through the mixed1024 B32 exact
wave, both separately and as one pooled batch.  The purpose is to determine
whether the newer dense recursion has reduced the repair set enough to make a
fixed specialist tail economical.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e817_exact31_dense_bypass_screen.json"
DECLARED_SEED = 770002
EFFECTIVE_SEED = benchmark_input_seed(DECLARED_SEED)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def timed(function, repeats: int = 7) -> dict:
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def route_masks(matrix: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(matrix)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered)


@torch.no_grad()
def dense_call(matrix: torch.Tensor):
    return sub._dense_1024_specialized(matrix, low_precision_sign=True)


@torch.no_grad()
def evaluate(name: str, matrix: torch.Tensor) -> dict:
    row = {"name": name, "batch": int(matrix.shape[0])}
    try:
        output = dense_call(matrix)
        row["finite"] = bool(all(torch.isfinite(x).all().item() for x in output))
        row["checker"] = list(check_implementation(matrix, output))
        row["timing"] = timed(lambda: dense_call(matrix))
    except Exception as error:
        torch.cuda.synchronize()
        row.update(
            {
                "finite": False,
                "checker": [False, f"raised {type(error).__name__}: {error}"],
                "timing": None,
            }
        )
    print(
        f"{name:10s} batch={row['batch']:2d} "
        f"pass={row['checker'][0]} "
        f"time={None if row['timing'] is None else row['timing']['median_ms']}",
        flush=True,
    )
    print(row["checker"][1], flush=True)
    return row


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift before run: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("E817 requires the default CUDA stream")

    matrix = generate_input(60, 1024, 2, EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, 1024, EFFECTIVE_SEED)
    _, _, _, exact = route_masks(matrix)
    exact_matrix = matrix[exact].contiguous()
    exact_labels = labels[exact]

    production_output = sub._e549_owned_exact1024(exact_matrix)
    production = {
        "checker": list(check_implementation(exact_matrix, production_output)),
        "timing": timed(lambda: sub._e549_owned_exact1024(exact_matrix)),
    }
    del production_output

    rows = [evaluate("pooled", exact_matrix)]
    counts = {}
    for index, profile in enumerate(ref._MIXED_PROFILES):
        mask = exact_labels == index
        count = int(mask.sum().item())
        if count:
            counts[profile] = count
            rows.append(evaluate(profile, exact_matrix[mask].contiguous()))

    result = {
        "experiment": "E817 current dense1024 recursion on mixed1024 exact31",
        "submission_sha256": EXPECTED_HASH,
        "submission_sha256_at_finish": source_hash(),
        "declared_seed": DECLARED_SEED,
        "effective_seed": EFFECTIVE_SEED,
        "default_stream_verified": True,
        "exact_count": int(exact.sum().item()),
        "profile_counts": counts,
        "production_exact31": production,
        "dense_bypass": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
