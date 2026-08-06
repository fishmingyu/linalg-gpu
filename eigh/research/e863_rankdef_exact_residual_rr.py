"""E863: replace the positive384 full Rayleigh matrix by exact residual stats.

The old repair materializes Q.T @ (A @ Q) only to obtain its diagonal, row
off-diagonal energies, and a selected 16x16 block.  Because Q is square, the
same ranking is available from ||Aq_j-lambda_j q_j||_2.  Compute those column
statistics in one bandwidth kernel and gather the selected products from A@Q;
the only remaining projection is the 16x16 local Rayleigh--Ritz problem.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3a9746f8e282a30ebc186598dacf9b109709a79597f0f0569790724fa354de17"
OUTPUT = ROOT / "results/e863_rankdef_exact_residual_rr_3a9746f8.json"
ORIGINAL = sub._rankdef_positive384_fast
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


@triton.jit
def exact_residual_stats_kernel(
    vectors,
    products,
    values,
    energy,
    n: tl.constexpr,
    block_n: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    group = tl.program_id(1)
    rows = tl.arange(0, block_n)[:, None]
    column_ids = group * block_cols + tl.arange(0, block_cols)
    columns = column_ids[None, :]
    mask = (rows < n) & (columns < n)
    offsets = batch * n * n + rows * n + columns
    q = tl.load(vectors + offsets, mask=mask, other=0.0).to(tl.float32)
    aq = tl.load(products + offsets, mask=mask, other=0.0).to(tl.float32)
    rayleigh = tl.sum(q * aq, axis=0)
    residual = aq - q * rayleigh[None, :]
    output_offsets = batch * n + column_ids
    output_mask = column_ids < n
    tl.store(values + output_offsets, rayleigh, mask=output_mask)
    tl.store(
        energy + output_offsets,
        tl.sum(residual * residual, axis=0),
        mask=output_mask,
    )


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate(block_cols: int):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_positive384_fast(",
        f"def e863_positive384_c{block_cols}(",
        1,
    )
    begin = source.index("    aq = data @ vectors")
    prefix = source[:begin]
    tail = f'''    aq = data @ vectors
    values = torch.empty((batch, 384), device=data.device, dtype=torch.float32)
    residual_energy = torch.empty_like(values)
    exact_residual_stats_kernel[(batch, triton.cdiv(384, {block_cols}))](
        vectors,
        aq,
        values,
        residual_energy,
        n=384,
        block_n=512,
        block_cols={block_cols},
        num_warps=8,
        num_stages=1,
    )
    indices = residual_energy.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_products = aq.gather(2, gather)
    local = selected.mT @ selected_products
    local = 0.5 * (local + local.mT)
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values
'''
    namespace = dict(sub.__dict__)
    namespace.update(
        exact_residual_stats_kernel=exact_residual_stats_kernel,
        triton=triton,
    )
    exec(compile(prefix + tail, __file__, "exec"), namespace)
    return namespace[f"e863_positive384_c{block_cols}"]


CANDIDATES = {count: build_candidate(count) for count in (32, 64)}


@contextmanager
def patched(block_cols: int | None):
    sub._rankdef_positive384_fast = (
        ORIGINAL if block_cols is None else CANDIDATES[block_cols]
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@contextmanager
def exact_fallback_calls():
    original = torch.linalg.eigh
    calls = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 384:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield calls
    finally:
        torch.linalg.eigh = original


@torch.no_grad()
def run(data: torch.Tensor, block_cols: int | None) -> dict:
    with exact_fallback_calls() as calls:
        with patched(block_cols):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "fallbacks": calls,
    }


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


def paired(data: torch.Tensor, block_cols: int, pairs: int = 24) -> dict:
    def call(value):
        with patched(value):
            return sub.custom_kernel(data)

    old = lambda: call(None)
    new = lambda: call(block_cols)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"unexpected submission hash {source_hash()}")
    actual = matrix_for()
    variants = {}
    for block_cols in CANDIDATES:
        baseline = run(actual, None)
        candidate = run(actual, block_cols)
        safe = (
            candidate["checker"][0]
            and candidate["finite"]
            and candidate["fallbacks"] == baseline["fallbacks"]
        )
        variants[str(block_cols)] = {
            "safe_actual": safe,
            "baseline": baseline,
            "candidate": candidate,
        }
        print(block_cols, variants[str(block_cols)])
    safe_counts = [
        count for count in CANDIDATES if variants[str(count)]["safe_actual"]
    ]
    selected = None
    micro = {}
    if safe_counts:
        for count in safe_counts:
            micro[str(count)] = paired(actual, count, pairs=8)
        selected = max(
            safe_counts,
            key=lambda count: micro[str(count)]["paired_saving_median_ms"],
        )
    rotations = []
    all_safe = selected is not None
    if selected is not None:
        for rotation in ROTATIONS[1:]:
            data = matrix_for(rotation)
            baseline = run(data, None)
            candidate = run(data, selected)
            row_safe = (
                candidate["checker"][0]
                and candidate["finite"]
                and candidate["fallbacks"] == baseline["fallbacks"]
            )
            rotations.append(
                {
                    "rotation": rotation,
                    "safe": row_safe,
                    "baseline": baseline,
                    "candidate": candidate,
                }
            )
            all_safe &= row_safe
    parent = paired(actual, selected, pairs=24) if all_safe else None
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 0.75
            and parent["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E863 rankdef exact residual RR",
        "source_hash": source_hash(),
        "variants": variants,
        "micro_parent": micro,
        "selected": selected,
        "rotations": rotations,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
