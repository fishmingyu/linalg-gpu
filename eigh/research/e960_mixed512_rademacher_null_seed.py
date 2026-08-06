"""E960: robust Rademacher null seed for mixed512 low-rank rows.

The coordinate seed ``projector[:, :, :128]`` occasionally loses rank for a
near-rank matrix, forcing a full system 512x512 eigensolve.  Reuse the owned
stateless hash-Rademacher generator, project that dense seed once, and retain
the existing CQR schedule and final certificate.  Unsafe rows still have the
same exact fallback; this candidate aims to make it unnecessary.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "d2e961ff0b91527afcfe7d6b2b01b3e4a03d5f164af65cb1133f168e351efbfc"
OUTPUT = ROOT / "results/e960_mixed512_rademacher_null_d2e961ff.json"
ORIGINAL = sub._e212_mixed_lowrank512


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank512(",
        "def e960_mixed_lowrank512(",
        1,
    )
    old = """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )"""
    new = """        null_seed = torch.empty(
            (batch, 512, 128), device=data.device, dtype=torch.float32
        )
        null_total = null_seed.numel()
        _e095_rademacher128_kernel[(triton.cdiv(null_total, 256),)](
            null_seed, total=null_total, num_warps=8, num_stages=1
        )
        null = _rankdef_cqr128(
            projector @ null_seed,
            ridge=1.0e-6,
            gram_precision="highest",
        )"""
    if source.count(old) != 1:
        raise RuntimeError("E960 coordinate-null seed anchor changed")
    source = source.replace(old, new, 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["e960_mixed_lowrank512"]


CANDIDATE = build_candidate()


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e212_mixed_lowrank512 = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(matrix: torch.Tensor, enabled: bool, trace: bool = False):
    calls = []
    original_eigh = torch.linalg.eigh

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            calls.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    with patched(enabled):
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, calls


def elapsed(matrix, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = parent(matrix, enabled)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, pairs=24):
    parent(matrix, False); parent(matrix, True)
    parent(matrix, True); parent(matrix, False)
    a, b, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(matrix, enabled)
        a.append(row[False]); b.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    base_output, base_fallbacks = parent(matrix, False, trace=True)
    output, fallbacks = parent(matrix, True, trace=True)
    result = {
        "experiment": "E960 mixed512 Rademacher null seed",
        "submission_sha256": observed,
        "base_checker": list(check_implementation(matrix, base_output)),
        "checker": list(check_implementation(matrix, output)),
        "base_full512_fallbacks": base_fallbacks,
        "candidate_full512_fallbacks": fallbacks,
        "timing": None,
        "rotations": [],
        "decision": "CORRECTNESS_GATE",
    }
    if result["checker"][0] and not fallbacks:
        for rotation in (
            17, 5907, 99173, 20260703, 0, 1, 2, 3,
            7, 15, 42, 123, 1729, 8675309,
        ):
            local = matrix_for(rotation)
            local_output, local_fallbacks = parent(local, True, trace=True)
            checker = list(check_implementation(local, local_output))
            result["rotations"].append(
                {
                    "rotation": rotation,
                    "checker": checker,
                    "full512_fallbacks": local_fallbacks,
                }
            )
            if not checker[0] or local_fallbacks:
                break
        if len(result["rotations"]) == 14:
            result["timing"] = paired(matrix, pairs=24)
            result["decision"] = (
                "PROMOTE"
                if result["timing"]["paired_saving_median_ms"] >= 2.0
                else "NO_GO_PARENT"
            )
        else:
            result["decision"] = "ROTATION_OR_FALLBACK_GATE"
    result["submission_sha256_at_finish"] = source_hash()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
