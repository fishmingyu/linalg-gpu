"""E778: recursive owned 1024-column CholeskyQR for dense2048."""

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


OUTPUT = ROOT / "results/e778_owned_cqr1024.json"


@torch.no_grad()
def factor512_scaled(
    gram: torch.Tensor, scale: torch.Tensor, ridge: float
):
    l00 = sub._e084_potrf256_strided(
        gram, scale, leading_dimension=512,
        row_offset=0, column_offset=0, ridge=ridge,
    )
    l10 = sub._e084_trsm256_simt_strided(
        gram, l00, source_rows=512, source_columns=512,
        row_offset=256, column_offset=0, rows=256,
    )
    schur = torch.baddbmm(
        gram[:, 256:, 256:], l10, l10.mT,
        beta=1.0, alpha=-1.0,
    )
    l11 = sub._e084_potrf256_strided(
        schur, scale, leading_dimension=256,
        row_offset=0, column_offset=0, ridge=ridge,
    )
    return l00, l10, l11


@torch.no_grad()
def factor1024(gram: torch.Tensor, ridge: float):
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    left = factor512_scaled(
        gram[:, :512, :512].contiguous(), scale, ridge
    )
    coupling = sub._e084_solve512(
        gram[:, 512:, :512].contiguous(), left
    )
    schur = torch.baddbmm(
        gram[:, 512:, 512:], coupling, coupling.mT,
        beta=1.0, alpha=-1.0,
    )
    right = factor512_scaled(schur, scale, ridge)
    return left, coupling, right


@torch.no_grad()
def solve1024(matrix: torch.Tensor, factors):
    left, coupling, right = factors
    first = sub._e084_solve512(
        matrix[:, :, :512].contiguous(), left
    )
    residual = torch.baddbmm(
        matrix[:, :, 512:], first, coupling.mT,
        beta=1.0, alpha=-1.0,
    )
    second = sub._e084_solve512(residual, right)
    return torch.cat((first, second), dim=2)


@torch.no_grad()
def owned_cqr1024(
    matrix: torch.Tensor,
    *,
    passes: int = 1,
    ridge: float = 1.0e-6,
    final_ridge: float = 1.0e-8,
    inverse_precision: str = "highest",
    gram_precision: str = "high",
):
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        local_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = solve1024(result, factor1024(gram, local_ridge))
    return result


def timed(call, repeats):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(2):
        call()
    torch.cuda.synchronize()
    for _ in range(repeats):
        begin.record()
        call()
        end.record()
        end.synchronize()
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
        production_output = sub._guarded_large_eigh(data)
    finally:
        sub.cholesky_orthonormalize = original
    if len(captured) != 3:
        raise RuntimeError(f"expected three rank1024 CQR calls, got {len(captured)}")

    stage_rows = []
    for index, (matrix, kwargs) in enumerate(captured):
        production = original(matrix, **kwargs)
        candidate = owned_cqr1024(matrix, **kwargs)
        identity = torch.eye(1024, device=matrix.device)
        stage_rows.append({
            "index": index,
            "production_orth_l1": float(
                (production.mT @ production - identity).abs().sum(1).amax()
            ),
            "candidate_orth_l1": float(
                (candidate.mT @ candidate - identity).abs().sum(1).amax()
            ),
            "production_samples_ms": timed(
                lambda m=matrix, k=kwargs: original(m, **k), 8
            ),
            "candidate_samples_ms": timed(
                lambda m=matrix, k=kwargs: owned_cqr1024(m, **k), 8
            ),
        })
        stage_rows[-1]["production_median_ms"] = float(
            torch.tensor(stage_rows[-1]["production_samples_ms"]).median()
        )
        stage_rows[-1]["candidate_median_ms"] = float(
            torch.tensor(stage_rows[-1]["candidate_samples_ms"]).median()
        )

    def dispatch(matrix, **kwargs):
        if matrix.shape[-1] == 1024:
            return owned_cqr1024(matrix, **kwargs)
        return original(matrix, **kwargs)

    production_samples = timed(lambda: sub._guarded_large_eigh(data), 6)
    sub.cholesky_orthonormalize = dispatch
    try:
        candidate_output = sub._guarded_large_eigh(data)
        candidate_samples = timed(lambda: sub._guarded_large_eigh(data), 6)
    finally:
        sub.cholesky_orthonormalize = original
    production_check = check_implementation(data, production_output)
    candidate_check = check_implementation(data, candidate_output)
    production_median = float(torch.tensor(production_samples).median())
    candidate_median = float(torch.tensor(candidate_samples).median())
    result = {
        "experiment": "E778 recursive owned CQR1024",
        "captured_calls": len(captured),
        "stage_rows": stage_rows,
        "production_checker": list(production_check),
        "candidate_checker": list(candidate_check),
        "parent_production_median_ms": production_median,
        "parent_candidate_median_ms": candidate_median,
        "parent_saving_ms": production_median - candidate_median,
        "decision": (
            "ADVANCE"
            if candidate_check[0] and candidate_median < 0.98 * production_median
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
