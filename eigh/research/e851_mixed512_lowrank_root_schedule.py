"""E851: shorten the mixed512 lowrank n384 root schedule.

E846's exact n192 children reduce the accuracy burden on the parent range.
This candidate removes one cubic sign step and replaces the final CQR192
checkpoint by column normalization.  The unchanged outer n512 Newton and
certificate remain authoritative.  The complete mixed512 parent decides.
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


EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
OUTPUT = ROOT / "results/e853_mixed512_lowrank_quintic_sign.json"
ORIGINAL_ROOT = sub._e212_mixed_lowrank_root_split
PAIRS = 20


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_root(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    ratio = 10.0 ** (2.0 / 383.0)
    lower_edge = 0.01
    trace_center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    mean = sub._e212_mixed_lowrank_mean(lower_edge, 384)
    scale = trace_center / mean
    lower = lower_edge * scale
    upper = scale
    midpoint = lower_edge * ratio ** (rank - 0.5)
    center = (midpoint / mean) * trace_center
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric_half(data, center, radius)
    for _ in range(3):
        square = sign @ sign
        sign = torch.baddbmm(
            sign, sign, square, beta=1.5, alpha=-0.5
        )
    sign = sub._quintic_sign_corrected_step(sign)
    square = sign @ sign
    sign = torch.baddbmm(
        sign, sign, square, beta=1.5, alpha=-0.5
    )
    projector = sub._e483_half_sign_projector(sign)
    low = projector[:, :, :rank].contiguous()
    low = sub._rankdef_cqr192(
        low, ridge=1.0e-6, gram_precision="highest"
    )
    operator = projector @ projector
    for _ in range(2):
        low = sub.normalize_columns_(operator @ low)
    low = sub._rankdef_cqr192(
        projector @ low, ridge=1.0e-6, gram_precision="high"
    )
    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = sub._rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="highest"
            )
        else:
            low = sub.normalize_columns_(low)
    high = sub._rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children


@contextmanager
def patched(candidate: bool):
    sub._e212_mixed_lowrank_root_split = (
        candidate_root if candidate else ORIGINAL_ROOT
    )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank_root_split = ORIGINAL_ROOT


def matrix() -> torch.Tensor:
    return generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix()
    production_output = parent(data, False)
    candidate_output = parent(data, True)
    checks = {
        "production": list(check_implementation(data, production_output)),
        "candidate": list(check_implementation(data, candidate_output)),
        "candidate_finite": bool(
            torch.isfinite(candidate_output[0]).all()
            and torch.isfinite(candidate_output[1]).all()
        ),
    }
    if not checks["candidate"][0] or not checks["candidate_finite"]:
        result = {
            "experiment": "E853 mixed512 lowrank quintic sign",
            "source_hash": observed,
            "checks": checks,
            "decision": "NO_GO_CORRECTNESS",
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return

    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(PAIRS):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for is_candidate in order:
            name = "candidate" if is_candidate else "production"
            row[name] = elapsed(lambda c=is_candidate: parent(data, c))
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"pair={index + 1:02d}/{PAIRS} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    timing = {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E853 mixed512 lowrank quintic sign",
        "source_hash": observed,
        "checks": checks,
        "timing": timing,
        "decision": (
            "GO" if timing["paired_saving_median_ms"] >= 0.75
            and timing["wins"] >= 15 else "NO_GO_PARENT_BELOW_0P75MS"
        ),
    }
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
