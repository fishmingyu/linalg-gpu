"""E779: remove full identity materialization from rank1024 CQR."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


OUTPUT = ROOT / "results/e779_cqr_inplace_ridge.json"


@torch.no_grad()
def inplace_cqr(matrix: torch.Tensor, **kwargs):
    passes = kwargs.get("passes", 2)
    ridge = kwargs.get("ridge", 1.0e-5)
    final_ridge = kwargs.get("final_ridge", 1.0e-8)
    inverse_precision = kwargs.get("inverse_precision", "highest")
    gram_precision = kwargs.get("gram_precision", "highest")
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        local_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram.diagonal(dim1=-2, dim2=-1).add_(
            local_ridge * scale[:, None]
        )
        lower = torch.linalg.cholesky(gram)
        result = sub.block_inverse_triangular_solve(
            result, lower, precision=inverse_precision
        )
    return result


def timed(call, repeats):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    for _ in range(repeats):
        begin.record(); call(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end))
    return samples


@torch.no_grad()
def main():
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    original = sub.cholesky_orthonormalize
    captured = []

    def capture(matrix, **kwargs):
        if matrix.shape[-1] == 1024:
            captured.append((matrix.clone(), dict(kwargs)))
        return original(matrix, **kwargs)

    sub.cholesky_orthonormalize = capture
    try:
        sub._guarded_large_eigh(data)
    finally:
        sub.cholesky_orthonormalize = original
    if len(captured) != 3:
        raise RuntimeError(f"expected three captures, got {len(captured)}")
    stages = []
    for index, (matrix, kwargs) in enumerate(captured):
        production = original(matrix, **kwargs)
        candidate = inplace_cqr(matrix, **kwargs)
        stages.append({
            "index": index,
            "max_abs_difference": float((candidate - production).abs().max()),
            "production_samples_ms": timed(
                lambda m=matrix, k=kwargs: original(m, **k), 12
            ),
            "candidate_samples_ms": timed(
                lambda m=matrix, k=kwargs: inplace_cqr(m, **k), 12
            ),
        })
        for key in ("production", "candidate"):
            stages[-1][f"{key}_median_ms"] = float(
                torch.tensor(stages[-1][f"{key}_samples_ms"]).median()
            )

    def dispatch(matrix, **kwargs):
        return inplace_cqr(matrix, **kwargs) if matrix.shape[-1] == 1024 else original(matrix, **kwargs)

    production_samples = timed(lambda: sub._guarded_large_eigh(data), 8)
    sub.cholesky_orthonormalize = dispatch
    try:
        output = sub._guarded_large_eigh(data)
        candidate_samples = timed(lambda: sub._guarded_large_eigh(data), 8)
    finally:
        sub.cholesky_orthonormalize = original
    checked = check_implementation(data, output)
    production_median = float(torch.tensor(production_samples).median())
    candidate_median = float(torch.tensor(candidate_samples).median())
    result = {
        "experiment": "E779 rank1024 CQR in-place ridge",
        "stages": stages,
        "checker": list(checked),
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "saving_ms": production_median - candidate_median,
        "decision": "ADVANCE" if checked[0] and candidate_median < production_median - 0.1 else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
