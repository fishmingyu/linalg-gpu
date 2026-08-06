"""E1680: precision economics for E1679's analytic high-CQR route."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1679_n352_analytic_high_cqr as analytic
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1680_n352_analytic_precision_sweep.json"
CONFIGS = (("high", "highest"), ("high", "high"), ("highest", "high"))


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def set_config(config):
    analytic.SMALL_PRECISION, analytic.FINAL_PRECISION = config


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(40, 352, 1, benchmark_input_seed(123456), "dense")
    rows = []
    for config in CONFIGS:
        set_config(config)
        output = analytic.parent(data, True)
        torch.cuda.synchronize()
        checker = list(check_implementation(data, output))
        timing = analytic.paired(data, pairs=20) if checker[0] else None
        row = {"config": list(config), "checker": checker, "parent_ab": timing}
        rows.append(row)
        print(row, flush=True)
    result = {
        "experiment": "E1680 n352 analytic precision sweep",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "variants": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
