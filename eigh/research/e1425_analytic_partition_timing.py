"""E1425: timing gate for analytic-center exact31 partition."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1411_rankdef_boundary_diagnostic import (
    identity_boundary, system_boundary,
)
from research.e1420_slq_boundary_rr import root_repair
from research.e1423_analytic_profile_centers import candidate_policy
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1425_analytic_partition_timing.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def output_policy(boundary):
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = boundary
    try:
        yield
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF


@torch.no_grad()
def specialist(data, profile):
    if profile == "rankdef":
        signs, boundary, repair = (10, 12), identity_boundary, 0
    elif profile == "nearrank":
        signs, boundary, repair = (10, 12), system_boundary, 8
    elif profile == "spectrum":
        signs, boundary, repair = (16, 18), identity_boundary, 0
    else:
        raise ValueError(profile)
    with output_policy(boundary), candidate_policy(profile):
        output = owned.candidate(data, *signs, False)
    return root_repair(data, output, repair)


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    groups = {}
    for profile in sorted(set(profiles)):
        indices = torch.tensor(
            [i for i, value in enumerate(profiles) if value == profile],
            device=exact.device,
        )
        groups[profile] = exact.index_select(0, indices).contiguous()

    rows = []
    for profile in ("rankdef", "nearrank", "spectrum"):
        data = groups[profile]
        candidate_output = specialist(data, profile)
        row = {
            "profile": profile,
            "count": data.shape[0],
            "checker": list(check_implementation(data, candidate_output)),
            "candidate_samples_ms": [
                elapsed(lambda d=data, p=profile: specialist(d, p))
                for _ in range(7)
            ],
            "b32_samples_ms": [
                elapsed(lambda d=data: sub._e549_owned_exact1024(d))
                for _ in range(7)
            ],
        }
        row["candidate_median_ms"] = statistics.median(
            row["candidate_samples_ms"]
        )
        row["b32_median_ms"] = statistics.median(row["b32_samples_ms"])
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
        del candidate_output

    fallback_profiles = ("band", "rowscale", "psd")
    fallback = torch.cat([groups[p] for p in fallback_profiles], dim=0)

    def partitioned():
        outputs = [sub._e549_owned_exact1024(fallback)]
        outputs.extend(specialist(groups[p], p)
                       for p in ("rankdef", "nearrank", "spectrum"))
        return outputs

    baseline_samples = [
        elapsed(lambda: sub._e549_owned_exact1024(exact)) for _ in range(9)
    ]
    partition_samples = [elapsed(partitioned) for _ in range(9)]
    result = {
        "experiment": "E1425 analytic exact31 partition timing",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "profiles": rows,
        "fallback_count": fallback.shape[0],
        "baseline_samples_ms": baseline_samples,
        "baseline_median_ms": statistics.median(baseline_samples),
        "partition_samples_ms": partition_samples,
        "partition_median_ms": statistics.median(partition_samples),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
