"""E970: fuse Chebyshev affine recurrence into baddbmm epilogues."""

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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e970_mixed512_fused_chebyshev_bad6f6e3.json"
ORIGINAL = sub._e212_mixed_lowrank512


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def fused_filter(data, upper, doublings):
    batch, n, _ = data.shape
    radius = 0.99
    t0 = 2.0 / radius - 1.0
    identity = torch.eye(n, device=data.device).expand(batch, -1, -1)
    projector = sub._identity_minus_scaled(data, upper)
    projector.mul_(2.0 / (radius * t0))
    projector.diagonal(dim1=-2, dim2=-1).sub_(1.0 / t0)
    control = t0
    for _ in range(doublings):
        next_control = 2.0 * control * control - 1.0
        projector = torch.baddbmm(
            identity,
            projector,
            projector,
            beta=-1.0 / next_control,
            alpha=2.0 * control * control / next_control,
        )
        control = next_control
    return 0.5 * (projector + projector.mT)


def build_candidate(doublings):
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank512(", f"def e970_lowrank_d{doublings}(", 1
    )
    old = """        projector = _identity_minus_scaled(data, upper)
        for _ in range(8):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)"""
    new = f"""        projector = e970_fused_filter(data, upper, {doublings})"""
    if source.count(old) != 1:
        raise RuntimeError("lowrank projector anchor changed")
    namespace = dict(sub.__dict__)
    namespace["e970_fused_filter"] = fused_filter
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e970_lowrank_d{doublings}"]


CANDIDATES = {d: build_candidate(d) for d in (5, 6)}


@contextlib.contextmanager
def patched(doublings):
    sub._e212_mixed_lowrank512 = ORIGINAL if doublings is None else CANDIDATES[doublings]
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
    variants = {"base": (None, ORIGINAL), "degree32": (5, CANDIDATES[5]), "degree64": (6, CANDIDATES[6])}
    screen = {}
    for name, (doublings, function) in variants.items():
        output = function(lowrank)
        checker = list(check_implementation(lowrank, output))
        function(lowrank); torch.cuda.synchronize()
        samples = [elapsed(lambda function=function: function(lowrank)) for _ in range(16)]
        screen[name] = {
            "doublings": doublings,
            "checker": checker,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print(name, screen[name], flush=True)
    eligible = [name for name in ("degree32", "degree64") if screen[name]["checker"][0]]
    best = min(eligible, key=lambda name: screen[name]["median_ms"]) if eligible else None
    parent = None
    if best and screen[best]["median_ms"] < screen["base"]["median_ms"] - 0.20:
        selected = variants[best][0]
        def run(doublings):
            with patched(doublings):
                return sub.custom_kernel(data)
        run(None); run(selected); run(selected); run(None); torch.cuda.synchronize()
        base_samples, new_samples, savings = [], [], []
        for index in range(28):
            order = (None, selected) if not index & 1 else (selected, None)
            row = {d: elapsed(lambda d=d: run(d)) for d in order}
            base_samples.append(row[None]); new_samples.append(row[selected])
            savings.append(row[None] - row[selected])
        with patched(selected):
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
        "experiment": "E970 fused Chebyshev lowrank null filter",
        "submission_sha256": observed,
        "lowrank_count": int(lowrank.shape[0]),
        "screen": screen,
        "selected": best,
        "parent": parent,
        "decision": "CONTINUE_ROTATIONS" if parent and parent["checker"][0] and parent["paired_saving_median_ms"] >= 0.20 and parent["wins"] >= 21 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
