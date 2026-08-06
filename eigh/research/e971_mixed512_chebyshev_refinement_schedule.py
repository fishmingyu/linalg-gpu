"""E971: shorten lowrank null refinement after the stronger E970 filter."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e970_mixed512_fused_chebyshev_null import fused_filter
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e971_mixed512_chebyshev_refinement_bad6f6e3.json"
ORIGINAL = sub._e212_mixed_lowrank512


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


ORIGINAL_REFINEMENT = """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )
        null = normalize_columns_(projector @ null)
        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            else:
                null = _rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )"""

SCHEDULES = {
    "one_apply_cqr": """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )
        null = _rankdef_cqr128(
            projector @ null, ridge=1.0e-7, gram_precision="high"
        )""",
    "two_apply_cqr": """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )
        null = normalize_columns_(projector @ null)
        null = _rankdef_cqr128(
            projector @ null, ridge=1.0e-7, gram_precision="high"
        )""",
    "one_apply_norm": """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )
        null = normalize_columns_(projector @ null)""",
    "initial_only": """        null = _rankdef_cqr128(
            projector[:, :, :128].clone(),
            ridge=1.0e-6,
            gram_precision="highest",
        )""",
}


def build_candidate(name):
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank512(", f"def e971_{name}(", 1
    )
    projector_old = """        projector = _identity_minus_scaled(data, upper)
        for _ in range(8):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)"""
    projector_new = """        projector = e971_fused_filter(data, upper, 5)"""
    if source.count(projector_old) != 1 or source.count(ORIGINAL_REFINEMENT) != 1:
        raise RuntimeError("lowrank source anchor changed")
    source = source.replace(projector_old, projector_new, 1)
    source = source.replace(ORIGINAL_REFINEMENT, SCHEDULES[name], 1)
    namespace = dict(sub.__dict__)
    namespace["e971_fused_filter"] = fused_filter
    exec(source, namespace)
    return namespace[f"e971_{name}"]


CANDIDATES = {name: build_candidate(name) for name in SCHEDULES}


@contextlib.contextmanager
def patched(name):
    sub._e212_mixed_lowrank512 = ORIGINAL if name is None else CANDIDATES[name]
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    lowrank = data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
    functions = {"base": ORIGINAL, **CANDIDATES}
    screen = {}
    for name, function in functions.items():
        output = function(lowrank)
        checker = list(check_implementation(lowrank, output))
        function(lowrank); torch.cuda.synchronize()
        samples = [elapsed(lambda function=function: function(lowrank)) for _ in range(12)]
        screen[name] = {
            "checker": checker,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print(name, screen[name], flush=True)
    eligible = [name for name in CANDIDATES if screen[name]["checker"][0] and screen[name]["median_ms"] < screen["base"]["median_ms"] - 0.30]
    best = min(eligible, key=lambda name: screen[name]["median_ms"]) if eligible else None
    parent = None
    if best:
        def run(name):
            with patched(name):
                return sub.custom_kernel(data)
        run(None); run(best); run(best); run(None); torch.cuda.synchronize()
        base_samples, new_samples, savings = [], [], []
        for index in range(28):
            order = (None, best) if not index & 1 else (best, None)
            row = {name: elapsed(lambda name=name: run(name)) for name in order}
            base_samples.append(row[None]); new_samples.append(row[best])
            savings.append(row[None] - row[best])
        with patched(best):
            output = sub.custom_kernel(data)
        parent = {
            "candidate": best,
            "checker": list(check_implementation(data, output)),
            "base_median_ms": statistics.median(base_samples),
            "candidate_median_ms": statistics.median(new_samples),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "base_samples_ms": base_samples,
            "candidate_samples_ms": new_samples,
            "paired_savings_ms": savings,
        }
    result = {
        "experiment": "E971 Chebyshev lowrank refinement schedule",
        "submission_sha256": observed,
        "lowrank_count": int(lowrank.shape[0]),
        "screen": screen,
        "selected": best,
        "parent": parent,
        "decision": "CONTINUE_ROTATIONS" if parent and parent["checker"][0] and parent["paired_saving_median_ms"] >= 0.30 and parent["wins"] >= 21 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
