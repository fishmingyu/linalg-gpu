"""E860: algorithmic oracle for replacing dense512 n160 leaves by 2x n80.

This deliberately uses generic PyTorch Cholesky/eigh for the new n80 level.
It is a mathematical/work-DAG screen, not a submission candidate.  A custom
n80 leaf/CQR implementation is justified only if the recursive result is
correct and its untuned stage is within reach of the 4.2-ms production wave.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from utils import clear_l2_cache


EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
OUTPUT = ROOT / "results/e860_dense512_recursive80_oracle_d7692a21.json"
ORIGINAL = sub._e107_eigh160


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture_children(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def wrapper(matrix: torch.Tensor):
        captured.append(matrix.clone())
        return ORIGINAL(matrix)

    sub._e107_eigh160 = wrapper
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e107_eigh160 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one n160 wave, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def recursive80(
    matrix: torch.Tensor,
    *,
    sign_iterations: int,
    range_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, n, _ = matrix.shape

    def oracle_qr(value: torch.Tensor, **_kwargs) -> torch.Tensor:
        # Mathematical oracle only: distinguish a bad split from the
        # coordinate seed's rank-deficient Cholesky checkpoint.
        return torch.linalg.qr(value, mode="reduced").Q

    basis, children = sub.spectral_split_fast_cholesky(
        matrix,
        sign_iterations=sign_iterations,
        range_iterations=range_iterations,
        reorthogonalize_every=2,
        lanczos_steps=3,
        lanczos_probes=1,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        fused_sign_update=True,
        power_range_iteration=True,
        center_mode="adaptive",
        block_inverse_precision="high",
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=oracle_qr,
    )
    child_values, child_vectors = torch.linalg.eigh(children)
    low_child = child_vectors[:batch]
    high_child = child_vectors[batch:]
    low_values = child_values[:batch]
    high_values = child_values[batch:]
    low_basis = basis[:, :, :80]
    high_basis = basis[:, :, 80:]
    low_vectors = low_basis @ low_child
    high_vectors = high_basis @ high_child

    # Keep the same first-order block correction used by the production n320
    # split.  This makes the oracle judge the recursive DAG rather than an
    # avoidable soft-projector boundary error.
    cross_block = low_basis.mT @ matrix @ high_basis
    cross = low_child.mT @ cross_block @ high_child
    denominator = high_values[:, None, :] - low_values[:, :, None]
    floor = torch.where(
        denominator >= 0.0,
        torch.full_like(denominator, 1.0e-8),
        torch.full_like(denominator, -1.0e-8),
    )
    denominator = torch.where(denominator.abs() >= 1.0e-8, denominator, floor)
    correction = (cross / denominator).clamp(-0.05, 0.05)
    old_low, old_high = low_vectors, high_vectors
    low_vectors = old_low - old_high @ correction.mT
    high_vectors = old_high + old_low @ correction
    vectors = torch.cat((low_vectors, high_vectors), dim=-1)
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values = (vectors * (matrix @ vectors)).sum(dim=1)
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


@contextmanager
def patched(sign_iterations: int, range_iterations: int):
    sub._e107_eigh160 = lambda matrix: recursive80(
        matrix,
        sign_iterations=sign_iterations,
        range_iterations=range_iterations,
    )
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, sign_iterations: int, range_iterations: int):
    with patched(sign_iterations, range_iterations):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def measure(function, repeats: int = 5) -> dict:
    function(); function(); torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default stream required")

    data = generate_input(640, 512, 2, benchmark_input_seed(1029), "dense")
    children = capture_children(data)
    # First screen a representative 64-matrix slice.  Only a passing variant
    # is allowed to allocate/run the full 1280-child wave.
    subset = children[:64].contiguous()
    variants = ((5, 4), (6, 4), (6, 6), (7, 6), (8, 6))
    result = {
        "experiment": "E860 dense512 recursive n80 oracle",
        "source_hash": observed,
        "children_shape": list(children.shape),
        "production_stage": measure(lambda: ORIGINAL(children), 7),
        "variants": {},
    }
    eligible = []
    for sign_iterations, range_iterations in variants:
        key = f"sign{sign_iterations}_range{range_iterations}"
        try:
            output = recursive80(
                subset,
                sign_iterations=sign_iterations,
                range_iterations=range_iterations,
            )
            checker = check_implementation(subset, output)
            timing = measure(
                lambda s=sign_iterations, r=range_iterations: recursive80(
                    subset, sign_iterations=s, range_iterations=r
                ),
                3,
            )
            row = {
                "subset_checker": list(checker),
                "subset_timing": timing,
                "finite": bool(
                    torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
                ),
            }
            if checker[0] and row["finite"]:
                eligible.append((sign_iterations, range_iterations))
        except Exception as error:
            torch.cuda.synchronize()
            row = {"error": f"{type(error).__name__}: {error}"}
        result["variants"][key] = row
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(key, row, flush=True)

    if not eligible:
        result["decision"] = "NO_GO_SUBSET_CORRECTNESS"
    else:
        best = min(
            eligible,
            key=lambda item: result["variants"][f"sign{item[0]}_range{item[1]}"]
            ["subset_timing"]["median_ms"],
        )
        result["selected"] = list(best)
        full_output = recursive80(
            children, sign_iterations=best[0], range_iterations=best[1]
        )
        result["full_child_checker"] = list(
            check_implementation(children, full_output)
        )
        result["full_stage"] = measure(
            lambda: recursive80(
                children, sign_iterations=best[0], range_iterations=best[1]
            ),
            5,
        )
        parent_output = parent(data, best[0], best[1])
        result["parent_checker"] = list(check_implementation(data, parent_output))
        result["decision"] = (
            "PROMISING_BUILD_OWNED_N80"
            if result["parent_checker"][0]
            and result["full_stage"]["median_ms"] <= 8.0
            else "NO_GO_ORACLE"
        )
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
