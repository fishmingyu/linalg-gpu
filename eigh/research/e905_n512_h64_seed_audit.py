"""E905: wide-seed audit for the E904 n512 H64 precision frontier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e904_n512_h64_precision_frontier as e904


EXPECTED_HASH = "e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659"
ROTATIONS = (17, 5907, 99173, 20260703, 1234567, 314159265)
VARIANTS = {
    "single_h_residual_polar1": (False, False, False, 4, 1),
    "both_residual_no_polar": (False, False, False, 5, 0),
}


@torch.no_grad()
def run_case(label, data):
    rows = {}
    for name, config in VARIANTS.items():
        replay = e904.replay_for(config)
        scores, calls = [], []
        with e904.patches(replay, scores, calls):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        row = {
            "checker": list(check_implementation(data, output)),
            "replay_call_batches": calls,
        }
        if scores:
            score = scores[0]
            row.update(
                {
                    "band_score_min": float(score.min()),
                    "band_score_median": float(score.median()),
                    "band_score_max": float(score.max()),
                    "band_risk_count": int((score > 100.0).sum()),
                }
            )
        rows[name] = row
        del output
    print(label, json.dumps(rows), flush=True)
    return rows


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    results = {
        "experiment": "E905 n512 H64 wide-seed audit",
        "submission_sha256": digest,
        "benchmark_mixed512": {},
        "official_mixed512": {},
    }
    benchmark_seeds = [("actual", benchmark_input_seed(770001))]
    benchmark_seeds.extend(
        (
            f"rotation_{rotation}",
            benchmark_input_seed(_combine(770001, rotation)),
        )
        for rotation in ROTATIONS
    )
    for label, seed in benchmark_seeds:
        data = generate_input(640, 512, 2, seed, "mixed")
        results["benchmark_mixed512"][label] = {
            "seed": seed,
            "variants": run_case(f"benchmark_{label}", data),
        }
        del data
        torch.cuda.empty_cache()

    for rotation in ROTATIONS:
        seed = _combine(32532, rotation)
        data = generate_input(16, 512, 2, seed, "mixed")
        label = f"rotation_{rotation}"
        results["official_mixed512"][label] = {
            "seed": seed,
            "variants": run_case(f"official_{label}", data),
        }
        del data
        torch.cuda.empty_cache()

    path = ROOT / "results/e905_n512_h64_seed_audit_e66a5360.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
