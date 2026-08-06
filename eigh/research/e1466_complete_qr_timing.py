"""E1466: parent timing for owned root/child complete QR substitutions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp
from research.e1463_child_sign_precision import child_precision
from research.e1465_owned_complete_qr import (
    build_root_complete, build_child_complete,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1466_complete_qr_timing.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def run(exact, random_mask, parent_codes, root, child):
    with child_precision(child), child_exp.candidate(
        root, random_mask, parent_codes, 8, 2, 2.0
    ):
        return child_exp.owned.candidate(exact, 20, 22, False)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    configs = (("system", "system"), ("owned", "simt"),
               ("owned", "ieee"))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for root_mode, child_mode in configs:
            root = build_root_complete(root_mode)
            child = build_child_complete(child_mode)
            output = run(exact, random_mask, parent_codes, root, child)
            del output
            samples = [elapsed(lambda: run(
                exact, random_mask, parent_codes, root, child
            )) for _ in range(7)]
            row = {
                "root_complete": root_mode,
                "child_complete": child_mode,
                "samples_ms": samples,
                "median_ms": statistics.median(samples),
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1466 complete QR parent timing",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "production_b32_exact31_phase_sum_ms": 28.707,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
