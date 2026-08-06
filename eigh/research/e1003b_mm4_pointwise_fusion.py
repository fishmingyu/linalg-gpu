"""E1003b: Triton pointwise fusion around E1002a's 16 GEMMs.

The four GEMM dependencies per minimax step remain unchanged.  Triton kernels
fuse diagonal identity injection, factor construction, and transpose-average
symmetrization.  A second variant absorbs alpha into the initial inverse-root
iterate, removing both the scaled-Gram materialization and final scale pass.

Research only, E994 source lock, default CUDA queue, no streams/events.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation
from research import e1002a_dense2048_minimax_invsqrt as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1003b_mm4_pointwise_fusion_e33fa851.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
BETA = base.SCHEDULES["minimax4"][1]
INITIAL_SQUARE = base.SCHEDULES["minimax4"][0]


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@triton.jit
def _identity_minus_kernel(
    matrix,
    output,
    n: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_row = tl.program_id(1)
    tile_column = tl.program_id(2)
    row = tile_row * block + tl.arange(0, block)[:, None]
    column = tile_column * block + tl.arange(0, block)[None, :]
    mask = (row < n) & (column < n)
    offset = batch * n * n + row * n + column
    value = tl.load(matrix + offset, mask=mask, other=0.0).to(tl.float32)
    identity = tl.where(row == column, 1.0, 0.0)
    tl.store(output + offset, identity - value, mask=mask)


@triton.jit
def _factor_kernel(
    error,
    error_square,
    n: tl.constexpr,
    beta: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_row = tl.program_id(1)
    tile_column = tl.program_id(2)
    row = tile_row * block + tl.arange(0, block)[:, None]
    column = tile_column * block + tl.arange(0, block)[None, :]
    mask = (row < n) & (column < n)
    offset = batch * n * n + row * n + column
    first = tl.load(error + offset, mask=mask, other=0.0).to(tl.float32)
    second = tl.load(
        error_square + offset, mask=mask, other=0.0
    ).to(tl.float32)
    identity = tl.where(row == column, 1.0, 0.0)
    # Reuse error_square storage for the factor: its old value has no further
    # consumers once this pointwise boundary is reached.
    value = identity + 0.5 * first + beta * second
    tl.store(error_square + offset, value, mask=mask)


@triton.jit
def _symmetrize_kernel(
    matrix,
    output,
    n: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_row = tl.program_id(1)
    tile_column = tl.program_id(2)
    row = tile_row * block + tl.arange(0, block)[:, None]
    column = tile_column * block + tl.arange(0, block)[None, :]
    mask = (row < n) & (column < n)
    offset = batch * n * n + row * n + column
    transpose_offset = batch * n * n + column * n + row
    value = tl.load(matrix + offset, mask=mask, other=0.0).to(tl.float32)
    transpose = tl.load(
        matrix + transpose_offset, mask=mask, other=0.0
    ).to(tl.float32)
    tl.store(output + offset, 0.5 * (value + transpose), mask=mask)


@triton.jit
def _diagonal_init_kernel(
    output,
    alpha,
    n: tl.constexpr,
    initial_square: tl.constexpr,
    absorb_alpha: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_row = tl.program_id(1)
    tile_column = tl.program_id(2)
    row = tile_row * block + tl.arange(0, block)[:, None]
    column = tile_column * block + tl.arange(0, block)[None, :]
    mask = (row < n) & (column < n)
    offset = batch * n * n + row * n + column
    scale = tl.sqrt(initial_square)
    if absorb_alpha:
        scale *= tl.rsqrt(tl.load(alpha + batch).to(tl.float32))
    value = tl.where(row == column, scale, 0.0)
    tl.store(output + offset, value, mask=mask)


def _grid(batch: int, n: int, block: int = 32):
    tiles = triton.cdiv(n, block)
    return batch, tiles, tiles


@torch.no_grad()
def fused_invsqrt(value: torch.Tensor, *, absorb_alpha: bool) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = value.mT @ value
        batch, rank, _ = gram.shape
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        if absorb_alpha:
            operator = gram
        else:
            operator = gram / alpha[:, :, None]
        inverse_root = torch.empty_like(gram)
        _diagonal_init_kernel[_grid(batch, rank)](
            inverse_root,
            alpha,
            n=rank,
            initial_square=INITIAL_SQUARE,
            absorb_alpha=absorb_alpha,
            block=32,
            num_warps=4,
        )
        for coefficient in BETA:
            product = inverse_root @ (operator @ inverse_root)
            error = torch.empty_like(product)
            _identity_minus_kernel[_grid(batch, rank)](
                product,
                error,
                n=rank,
                block=32,
                num_warps=4,
            )
            factor = error @ error
            _factor_kernel[_grid(batch, rank)](
                error,
                factor,
                n=rank,
                beta=coefficient,
                block=32,
                num_warps=4,
            )
            product = inverse_root @ factor
            next_root = torch.empty_like(product)
            _symmetrize_kernel[_grid(batch, rank)](
                product,
                next_root,
                n=rank,
                block=32,
                num_warps=4,
            )
            inverse_root = next_root
        if not absorb_alpha:
            inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def epilogue_invsqrt(
    value: torch.Tensor, *, absorb_alpha: bool
) -> torch.Tensor:
    """Fuse E/factor formation into the existing CUTLASS GEMM epilogues."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = value.mT @ value
        batch, rank, _ = gram.shape
        identity = torch.eye(
            rank, device=value.device, dtype=value.dtype
        ).expand(batch, -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        if absorb_alpha:
            operator = gram
            diagonal = (
                INITIAL_SQUARE / alpha[:, 0]
            ).sqrt()[:, None].expand(-1, rank)
            inverse_root = torch.diag_embed(diagonal)
        else:
            operator = gram / alpha[:, :, None]
            inverse_root = identity * INITIAL_SQUARE**0.5
        for coefficient in BETA:
            inner = operator @ inverse_root
            # Preserve Z @ (G @ Z), but let the second GEMM's epilogue form E.
            error = torch.baddbmm(
                identity,
                inverse_root,
                inner,
                beta=1.0,
                alpha=-1.0,
            )
            # The third GEMM directly forms 0.5 E + beta E^2.  Adding the
            # identity touches only the 8x1024 diagonal rather than rereading
            # and rewriting the full 32-MiB factor.
            factor = torch.baddbmm(
                error,
                error,
                error,
                beta=0.5,
                alpha=coefficient,
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            product = inverse_root @ factor
            # lerp(a, a.T, 0.5) is exactly the desired transpose average in
            # one native pointwise launch.
            inverse_root = torch.lerp(product, product.mT, 0.5)
        if not absorb_alpha:
            inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


def candidate(value: torch.Tensor, variant: str) -> torch.Tensor:
    if variant == "native":
        return base.scheduled_invsqrt(value, "minimax4")
    if variant == "fused_scaled":
        return fused_invsqrt(value, absorb_alpha=False)
    if variant == "fused_absorbed":
        return fused_invsqrt(value, absorb_alpha=True)
    if variant == "epilogue_scaled":
        return epilogue_invsqrt(value, absorb_alpha=False)
    if variant == "epilogue_absorbed":
        return epilogue_invsqrt(value, absorb_alpha=True)
    raise ValueError(variant)


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired_stage(value: torch.Tensor, variant: str, pairs: int = 24) -> dict:
    functions = {
        "native": lambda: candidate(value, "native"),
        "candidate": lambda: candidate(value, variant),
    }
    for label in ("native", "candidate", "candidate", "native"):
        output = functions[label]()
        del output
    torch.cuda.synchronize()
    samples = {"native": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("native", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            row[label] = synchronized_ms(functions[label])
            samples[label].append(row[label])
        savings.append(row["native"] - row["candidate"])
    return {
        "pairs": pairs,
        "native_median_ms": statistics.median(samples["native"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def quality(value: torch.Tensor, variant: str) -> dict:
    reference = candidate(value, "native")
    output = candidate(value, variant)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        identity = torch.eye(1024, device=value.device).expand(
            value.shape[0], -1, -1
        )
        error = output.mT @ output - identity
    finally:
        torch.set_float32_matmul_precision(previous)
    return {
        "finite": bool(torch.isfinite(output).all().item()),
        "orth_scaled_fro_max": float(
            (error.norm(dim=(-2, -1)) / 1024**0.5).max()
        ),
        "orth_max_abs": float(error.abs().max()),
        "max_abs_difference_from_native": float(
            (output - reference).abs().max()
        ),
        "bitwise_equal": bool(torch.equal(output, reference)),
    }


@contextlib.contextmanager
def patched(variant: str):
    root_calls = 0

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal root_calls
        if value.shape[-2:] == (2048, 1024):
            index = root_calls
            root_calls += 1
            if index == 2:
                return candidate(value, variant)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


@torch.no_grad()
def parent_call(data: torch.Tensor, variant: str):
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        with patched(variant):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


@torch.no_grad()
def native_profile(value: torch.Tensor) -> dict:
    from torch.profiler import ProfilerActivity, profile

    output = candidate(value, "native")
    del output
    torch.cuda.synchronize()
    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=False,
        with_stack=False,
    ) as prof:
        output = candidate(value, "native")
        torch.cuda.synchronize()
    del output
    ordered = []
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        name = event.name
        if "cutlass" in name:
            if "_ntn_" in name:
                category = "gram_gemm"
            elif "s256x256" in name:
                category = "tall_apply_gemm"
            else:
                category = "iteration_square_gemm"
        elif "elementwise" in name or "reduce_kernel" in name:
            category = "pointwise_or_reduction"
        else:
            category = "other"
        ordered.append(
            {
                "name": name,
                "category": category,
                "device_time_us": float(event.device_time_total),
            }
        )
    aggregate = {}
    for row in ordered:
        item = aggregate.setdefault(
            row["category"], {"count": 0, "device_time_us": 0.0}
        )
        item["count"] += 1
        item["device_time_us"] += row["device_time_us"]
    return {"ordered": ordered, "aggregate": aggregate}


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    actual = base.matrix_for()
    baseline, exact, high, _ = base.capture_high(actual)
    result = {
        "experiment": "E1003b minimax4 pointwise fusion",
        "source_sha256": observed,
        "default_queue_only": True,
        "baseline": {
            "checker": list(check_implementation(actual, baseline)),
            "exact_n2048": exact,
        },
        "native_profile": native_profile(high),
        "variants": {},
        "selected": None,
        "actual": None,
        "decision": "NO_GO",
    }
    del baseline
    survivors = []
    for variant in (
        "fused_scaled",
        "fused_absorbed",
        "epilogue_scaled",
        "epilogue_absorbed",
    ):
        print("variant", variant, flush=True)
        row = {
            "quality": quality(high, variant),
            "timing": paired_stage(high, variant, 24),
        }
        row["stage_survivor"] = bool(
            row["quality"]["finite"]
            and row["quality"]["orth_scaled_fro_max"] <= 0.012
            and row["timing"]["paired_saving_median_ms"] >= 0.12
            and row["timing"]["wins"] >= 18
        )
        result["variants"][variant] = row
        if row["stage_survivor"]:
            survivors.append(variant)
        print(variant, row, flush=True)
    del high
    torch.cuda.empty_cache()
    if survivors:
        selected = max(
            survivors,
            key=lambda name: result["variants"][name]["timing"][
                "paired_saving_median_ms"
            ],
        )
        result["selected"] = selected
        output, exact = parent_call(actual, selected)
        checked = list(check_implementation(actual, output))
        result["actual"] = {
            "checker": checked,
            "exact_n2048": exact,
            "passed": bool(checked[0] and exact["rows"] == 0),
        }
        del output
        if result["actual"]["passed"]:
            result["decision"] = "PROMOTE_RESEARCH"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
