"""E975: replace rankdef512 P^32 by a fused degree-8/16 Chebyshev filter."""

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
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e975_rankdef512_chebyshev_bad6f6e3.json"
ORIGINAL = sub._rankdef_eigh_512_guarded


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def filter_rankdef(data, upper, doublings):
    batch, n, _ = data.shape
    radius = 0.9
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
        "def _rankdef_eigh_512_guarded(", f"def e975_rankdef_d{doublings}(", 1
    )
    old = """        projector = _identity_minus_scaled(data, upper)
        for _ in range(5):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)"""
    new = f"""        projector = e975_filter(data, upper, {doublings})"""
    if source.count(old) != 1:
        raise RuntimeError("rankdef projector anchor changed")
    namespace = dict(sub.__dict__)
    namespace["e975_filter"] = filter_rankdef
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e975_rankdef_d{doublings}"]


CANDIDATES = {d: build_candidate(d) for d in (3, 4)}


@contextlib.contextmanager
def patched(doublings):
    sub._rankdef_eigh_512_guarded = ORIGINAL if doublings is None else CANDIDATES[doublings]
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


def elapsed(matrix, doublings):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    with patched(doublings):
        output = sub.custom_kernel(matrix)
    end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    screen = {}
    variants = {"base": None, "degree8": 3, "degree16": 4}
    for name, doublings in variants.items():
        with patched(doublings):
            output = sub.custom_kernel(matrix)
        checker = list(check_implementation(matrix, output))
        elapsed(matrix, doublings)
        samples = [elapsed(matrix, doublings) for _ in range(12)]
        screen[name] = {
            "doublings": doublings,
            "checker": checker,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print(name, screen[name], flush=True)
    eligible = [name for name in ("degree8", "degree16") if screen[name]["checker"][0] and screen[name]["median_ms"] < screen["base"]["median_ms"] - 0.20]
    best = min(eligible, key=lambda name: screen[name]["median_ms"]) if eligible else None
    paired = None
    if best:
        selected = variants[best]
        elapsed(matrix, None); elapsed(matrix, selected); elapsed(matrix, selected); elapsed(matrix, None)
        base_samples, new_samples, savings = [], [], []
        for index in range(32):
            order = (None, selected) if not index & 1 else (selected, None)
            row = {d: elapsed(matrix, d) for d in order}
            base_samples.append(row[None]); new_samples.append(row[selected])
            savings.append(row[None] - row[selected])
        paired = {
            "candidate": best,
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
        "experiment": "E975 rankdef512 Chebyshev null filter",
        "submission_sha256": observed,
        "screen": screen,
        "selected": best,
        "paired": paired,
        "decision": "CONTINUE_ROTATIONS" if paired and paired["paired_saving_median_ms"] >= 0.20 and paired["wins"] >= 24 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
