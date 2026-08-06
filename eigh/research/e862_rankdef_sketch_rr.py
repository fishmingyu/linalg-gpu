"""E862: sketched top-16 RR for rankdef positive384.

Replace the full A@Q / Q.T@A@Q selection with deterministic Walsh residual
sketches.  Analytic logspace values provide the residual shift; only the
selected 16-column Rayleigh block is formed exactly.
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
OUTPUT = ROOT / "results/e862_rankdef_sketch_rr_d7692a21.json"
ORIGINAL = sub._rankdef_positive384_fast
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate(probe_count: int):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_positive384_fast(",
        f"def e862_positive384_p{probe_count}(",
        1,
    )
    begin = source.index("    aq = data @ vectors")
    prefix = source[:begin]
    tail = f'''    template = torch.logspace(
        -1.0, 0.0, 384, device=data.device, dtype=torch.float32
    )
    scale = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / template.sum()
    values = scale[:, None] * template[None, :]

    # A symmetric left sketch estimates every residual column at once:
    # Z.T (A Q - Q diag(lambda)) = (A Z).T Q - (Z.T Q) diag(lambda).
    probes = _rademacher_probes(384, {probe_count}, data.device)
    source_probe = data @ probes
    residual_sketch = (
        source_probe.mT @ vectors
        - (probes.mT @ vectors) * values[:, None, :]
    )
    indices = residual_sketch.square().sum(dim=1).topk(16, dim=1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    products = data @ selected
    local = selected.mT @ products
    local = 0.5 * (local + local.mT)
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 384, -1)
    )
    return vectors, values
'''
    namespace = dict(sub.__dict__)
    exec(compile(prefix + tail, __file__, "exec"), namespace)
    return namespace[f"e862_positive384_p{probe_count}"]


CANDIDATES = {count: build_candidate(count) for count in (8, 16, 32)}


@contextmanager
def patched(probe_count: int | None):
    sub._rankdef_positive384_fast = (
        ORIGINAL if probe_count is None else CANDIDATES[probe_count]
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
def run(data: torch.Tensor, probe_count: int | None) -> dict:
    with exact_fallback_calls() as calls:
        with patched(probe_count):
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


def paired(data: torch.Tensor, probe_count: int, pairs: int = 24) -> dict:
    def call(value):
        with patched(value):
            return sub.custom_kernel(data)

    old = lambda: call(None)
    new = lambda: call(probe_count)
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
    result = {
        "experiment": "E862 rankdef sketched RR",
        "source_hash": observed,
        "variants": {},
    }
    selected = None
    actual = None
    for probe_count in (8, 16, 32):
        rows = []
        safe = True
        for rotation in ROTATIONS:
            data = matrix_for(rotation)
            if rotation is None:
                actual = data
            baseline = run(data, None)
            candidate = run(data, probe_count)
            row = {
                "rotation": rotation,
                "baseline": baseline,
                "candidate": candidate,
                "fallback_parity": baseline["fallbacks"] == candidate["fallbacks"],
            }
            rows.append(row)
            safe &= bool(
                candidate["checker"][0]
                and candidate["finite"]
                and row["fallback_parity"]
            )
            if not safe:
                break
        result["variants"][str(probe_count)] = {
            "safe": safe,
            "rows": rows,
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(probe_count, result["variants"][str(probe_count)], flush=True)
        if safe:
            selected = probe_count
            break
    if selected is None:
        result["decision"] = "NO_GO_CORRECTNESS_OR_FALLBACK"
    else:
        result["selected"] = selected
        result["parent"] = paired(actual, selected)
        result["decision"] = (
            "GO"
            if result["parent"]["paired_saving_median_ms"] >= 0.75
            and result["parent"]["wins"] >= 18
            else "NO_GO_PARENT_GATE"
        )
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
