"""E1451: total and root-phase timing of the unified exact31 oracle DAG."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1450_hybrid_seed_unified_exact31 as unified
from research.e1397_exact31_oracle_median_center import exact_stats
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1451_unified_exact31_oracle_profile.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def root_profile(matrix, random_mask):
    batch, n, _ = matrix.shape
    rank, width = n // 2, n // 2 + 2
    names = []
    events = [torch.cuda.Event(True)]
    events[0].record()

    median, lower, upper = exact_stats(matrix)
    names.append("exact_stats")
    events.append(torch.cuda.Event(True)); events[-1].record()

    radius = torch.maximum(
        (lower - median).abs(), (upper - median).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric(matrix, median, radius)
    for _ in range(20):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    names.append("sign20_projector")
    events.append(torch.cuda.Event(True)); events[-1].record()

    identity = torch.eye(n, device=matrix.device)[:, :width]
    identity = identity.expand(batch, -1, -1)
    generator = torch.Generator(device=matrix.device)
    generator.manual_seed(20260706 + n + 2)
    random = torch.randn(
        (batch, n, width), device=matrix.device, dtype=matrix.dtype,
        generator=generator,
    ) / math.sqrt(float(n))
    low = torch.where(random_mask[:, None, None], random, identity).clone()
    names.append("hybrid_seed")
    events.append(torch.cuda.Event(True)); events[-1].record()

    for _ in range(3):
        low = projector @ low
    names.append("range3")
    events.append(torch.cuda.Event(True)); events[-1].record()

    low = torch.linalg.qr(low, mode="reduced")[0]
    names.append("thin_qr514")
    events.append(torch.cuda.Event(True)); events[-1].record()

    reduced = low.mT @ matrix @ low
    _, rotation = torch.linalg.eigh(reduced)
    low = low @ rotation[:, :, :rank]
    names.append("rr514")
    events.append(torch.cuda.Event(True)); events[-1].record()

    basis = torch.linalg.qr(low, mode="complete")[0]
    names.append("complete_qr1024")
    events.append(torch.cuda.Event(True)); events[-1].record()

    transformed = basis.mT @ matrix @ basis
    children = torch.cat((
        transformed[:, :rank, :rank], transformed[:, rank:, rank:]
    ), dim=0).contiguous()
    names.append("transform_children")
    events.append(torch.cuda.Event(True)); events[-1].record()
    events[-1].synchronize()
    phases = {
        name: float(events[i].elapsed_time(events[i + 1]))
        for i, name in enumerate(names)
    }
    return children, phases


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    # Warm every system and owned kernel before collecting queue timings.
    output = unified.run(exact, random_mask)
    del output
    root_profile(exact, random_mask)
    total_samples = [
        elapsed(lambda: unified.run(exact, random_mask)) for _ in range(9)
    ]
    root_samples = []
    for _ in range(5):
        clear_l2_cache()
        children, phases = root_profile(exact, random_mask)
        del children
        root_samples.append(phases)
    phase_medians = {
        name: statistics.median(sample[name] for sample in root_samples)
        for name in root_samples[0]
    }
    result = {
        "experiment": "E1451 unified exact31 oracle profile",
        "submission_sha256": EXPECTED,
        "batch": int(exact.shape[0]),
        "total_samples_ms": total_samples,
        "total_median_ms": statistics.median(total_samples),
        "root_phase_samples_ms": root_samples,
        "root_phase_medians_ms": phase_medians,
        "root_phase_sum_ms": sum(phase_medians.values()),
        "production_b32_exact31_phase_sum_ms": 28.707,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
