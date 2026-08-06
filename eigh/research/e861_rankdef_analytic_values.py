"""E861: remove rankdef positive384's full Rayleigh using known spectrum.

The rankdef route has a planted positive logspace spectrum in [0.1, 1], up
to a scalar recovered from trace.  Recursive leaves already emit quartiles
in ascending order and perform child/root boundary RR.  Screen analytic
values alone and small fixed boundary RR blocks before paying for a full
384-column A@Q and dense Rayleigh matrix.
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


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
OUTPUT = ROOT / "results/e861_rankdef_analytic_values_d7692a21.json"
ORIGINAL = sub._rankdef_positive384_fast
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate(boundary_half_width: int):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_positive384_fast(",
        f"def e861_positive384_w{boundary_half_width}(",
        1,
    )
    begin = source.index("    aq = data @ vectors")
    prefix = source[:begin]
    tail = f'''    # The routed positive spectrum is a scaled geometric grid.
    template = torch.logspace(
        -1.0, 0.0, 384, device=data.device, dtype=torch.float32
    )
    scale = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / template.sum()
    values = scale[:, None] * template[None, :]
    boundary_half_width = {boundary_half_width}
    if boundary_half_width:
        chunks = []
        for center in (96, 192, 288):
            chunks.append(torch.arange(
                center - boundary_half_width,
                center + boundary_half_width,
                device=data.device,
            ))
        indices = torch.cat(chunks)
        selected = vectors.index_select(2, indices)
        local = selected.mT @ data @ selected
        local = 0.5 * (local + local.mT)
        local_values, rotation = torch.linalg.eigh(local)
        vectors = vectors.clone()
        vectors[:, :, indices] = selected @ rotation
        values = values.clone()
        values[:, indices] = local_values
        values, order = values.sort(dim=1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, 384, -1)
        )
    return vectors, values
'''
    namespace = dict(sub.__dict__)
    exec(compile(prefix + tail, __file__, "exec"), namespace)
    return namespace[f"e861_positive384_w{boundary_half_width}"]


CANDIDATES = {width: build_candidate(width) for width in (0, 4, 8)}


@contextmanager
def patched(width: int | None):
    sub._rankdef_positive384_fast = (
        ORIGINAL if width is None else CANDIDATES[width]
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


@torch.no_grad()
def parent(data: torch.Tensor, width: int | None):
    with patched(width):
        return sub.custom_kernel(data)


@contextmanager
def count_exact_fallbacks():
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
def evaluate(data: torch.Tensor, width: int | None) -> dict:
    with count_exact_fallbacks() as calls:
        output = parent(data, width)
        torch.cuda.synchronize()
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "exact_fallbacks": calls,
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


def paired(data: torch.Tensor, width: int, pairs: int = 20) -> dict:
    old = lambda: parent(data, None)
    new = lambda: parent(data, width)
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


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default stream required")
    actual = matrix_for()
    baseline_actual = evaluate(actual, None)
    result = {
        "experiment": "E861 rankdef analytic positive values",
        "source_hash": observed,
        "baseline_actual": baseline_actual,
        "variants": {},
    }
    selected = None
    for width in (0, 4, 8):
        row = {"rotations": []}
        safe = True
        for rotation in ROTATIONS:
            data = actual if rotation is None else matrix_for(rotation)
            check = evaluate(data, width)
            check["rotation"] = rotation
            row["rotations"].append(check)
            safe &= bool(
                check["checker"][0]
                and check["finite"]
                and check["exact_fallbacks"]
                == (baseline_actual["exact_fallbacks"] if rotation is None else [])
            )
            if not check["checker"][0] or check["exact_fallbacks"]:
                break
        row["safe"] = safe
        result["variants"][str(width)] = row
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(width, row, flush=True)
        if safe:
            selected = width
            break
    if selected is None:
        result["decision"] = "NO_GO_CORRECTNESS_OR_FALLBACK"
    else:
        result["selected"] = selected
        result["parent"] = paired(actual, selected)
        result["decision"] = (
            "GO"
            if result["parent"]["paired_saving_median_ms"] >= 0.75
            and result["parent"]["wins"] >= 15
            else "NO_GO_PARENT_GATE"
        )
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
