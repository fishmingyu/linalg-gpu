"""E866: delete LAPACK-even's full Q.T @ A @ Q repair projection.

AQ is already required.  A fused column kernel obtains Rayleigh diagonals and
exact residual energies directly from (Q, AQ); only the selected top-96 block
is projected.  This is the n512 analogue of E864's promoted positive384 RR.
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


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e866_lapack_residual_rr_ca34738d.json"
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_FAST = sub._lapack_even_fast_solver
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e866_lapack_even_manual(", 1
    )
    begin = source.index("    aq = data @ q")
    end = source.index("    torch.set_float32_matmul_precision(previous)", begin)
    replacement = '''    if not (
        n == 512
        and repair_rank == 96
        and guard_rank == 96
        and guard_fraction == 0
    ):
        raise ValueError("E866 candidate is the fixed LAPACK fast route")
    aq = data @ q
    values = torch.empty((batch, 512), device=data.device, dtype=torch.float32)
    row_energy = torch.empty_like(values)
    _rankdef_positive384_residual_stats_kernel[
        (batch, triton.cdiv(512, 32))
    ](
        q,
        aq,
        values,
        row_energy,
        n=512,
        block_n=512,
        block_cols=32,
        num_warps=8,
        num_stages=1,
    )
    top = row_energy.topk(96, dim=-1)
    top_values = top.values
    indices = top.indices
    gather = indices[:, None, :].expand(-1, n, -1)
    selected = q.gather(2, gather)
    selected_products = aq.gather(2, gather)
    local = selected.mT @ selected_products
    rotation, local_values = _small_n96_eigh(local)
    q = q.clone()
    q.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    q = q.gather(2, order[:, None, :].expand(-1, n, -1))
'''
    source = source[:begin] + replacement + source[end:]
    namespace = dict(sub.__dict__)
    namespace["triton"] = triton
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e866_lapack_even_manual"]


CANDIDATE_MANUAL = build_candidate()


def candidate_fast(data: torch.Tensor, **kwargs):
    original = sub.lapack_even_manual
    sub.lapack_even_manual = CANDIDATE_MANUAL
    try:
        return ORIGINAL_FAST(data, **kwargs)
    finally:
        sub.lapack_even_manual = original


@contextmanager
def patched(candidate: bool):
    sub._lapack_even_fast_solver = candidate_fast if candidate else ORIGINAL_FAST
    try:
        yield
    finally:
        sub._lapack_even_fast_solver = ORIGINAL_FAST


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def row_keys(data: torch.Tensor) -> list[tuple[float, ...]]:
    sample = data[:, 0, :4].double().cpu()
    return [tuple(float(value) for value in row) for row in sample]


@torch.no_grad()
def run(data: torch.Tensor, candidate: bool) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    safe_rows = []
    exact_rows = []

    def safe_wrapper(local: torch.Tensor):
        safe_rows.extend(index_by_key[key] for key in row_keys(local))
        return ORIGINAL_SAFE(local)

    def eigh_wrapper(local, *args, **kwargs):
        if local.ndim == 3 and local.shape[-1] == 512:
            exact_rows.extend(index_by_key[key] for key in row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    sub._lapack_even_safe_solver = safe_wrapper
    torch.linalg.eigh = eigh_wrapper
    try:
        with patched(candidate):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "safe_rows": sorted(safe_rows),
        "exact_rows": sorted(exact_rows),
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


def paired(data: torch.Tensor, pairs: int = 24) -> dict:
    def call(candidate):
        with patched(candidate):
            return sub.custom_kernel(data)

    old = lambda: call(False)
    new = lambda: call(True)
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


def parity(old: dict, new: dict) -> bool:
    return bool(
        new["checker"][0]
        and new["finite"]
        and new["safe_rows"] == old["safe_rows"]
        and new["exact_rows"] == old["exact_rows"]
    )


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = []
    all_safe = True
    actual = None
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        if rotation is None:
            actual = data
        old = run(data, False)
        new = run(data, True)
        safe = parity(old, new)
        rows.append(
            {"rotation": rotation, "safe": safe, "baseline": old, "candidate": new}
        )
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe:
            break
    parent = paired(actual) if all_safe else None
    decision = "NO_GO_CORRECTNESS"
    if parent is not None:
        decision = (
            "GO"
            if parent["paired_saving_median_ms"] >= 0.75 and parent["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    result = {
        "experiment": "E866 LAPACK exact residual RR",
        "source_hash": source_hash(),
        "rows": rows,
        "all_safe": all_safe,
        "parent": parent,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
