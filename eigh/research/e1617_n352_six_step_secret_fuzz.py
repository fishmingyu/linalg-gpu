"""E1617: structure/condition/batch fuzz for E1616's selected n352 sign."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1616_n352_six_step_growth_scan import candidate_sign, patched


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "71ea1cef48cdd8dc56a6169fc39588eba92a5c23be6e74ce2b5f607b250e2e60"
OUTPUT = ROOT / "results/e1617_n352_six_step_secret_fuzz.json"
CANDIDATE = candidate_sign(1.9, 4)
SPECS = (
    (1, "dense", 0), (3, "dense", 1), (8, "dense", 2),
    (8, "dense", 4), (4, "dense", 6),
    (4, "spectrum", 1), (4, "spectrum", 2), (4, "spectrum", 4),
    (4, "psd", 1), (4, "psd", 2), (4, "psd", 4),
    (4, "rankdef", 0), (4, "nearrank", 0),
    (4, "repeated", 0), (4, "clustered", 0),
    (4, "diagonal", 2), (4, "band", 0),
    (4, "rowscale", 0), (4, "rowscale", 6),
    (8, "mixed", 2),
    (4, "lapack_dense_even_spectrum", 0),
    (4, "lapack_dense_geometric_spectrum", 0),
    (4, "lapack_dense_clustered_spectrum", 0),
    (4, "lapack_random_symmetric", 0),
    (4, "lapack_band_even_spectrum", 0),
)


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    rows = []
    for index, (batch, case, cond) in enumerate(SPECS):
        declared_seed = 610000 + index * 97
        data = generate_input(
            batch, 352, cond, benchmark_input_seed(declared_seed), case
        )
        production = sub.custom_kernel(data)
        with patched(CANDIDATE):
            candidate = sub.custom_kernel(data)
        baseline_check = list(check_implementation(data, production))
        candidate_check = list(check_implementation(data, candidate))
        row = {
            "batch": batch,
            "n": 352,
            "case": case,
            "cond": cond,
            "declared_seed": declared_seed,
            "input_seed": benchmark_input_seed(declared_seed),
            "baseline_checker": baseline_check,
            "candidate_checker": candidate_check,
            "vectors_max_abs_vs_production": float(
                (candidate[0] - production[0]).abs().amax()
            ),
            "values_max_abs_vs_production": float(
                (candidate[1] - production[1]).abs().amax()
            ),
        }
        rows.append(row)
        print(case, cond, batch, candidate_check, flush=True)
        del data, production, candidate
    result = {
        "experiment": "E1617 E1616 n352 secret-like structure fuzz",
        "submission_sha256": digest,
        "alpha": 1.9,
        "growth_steps": 4,
        "rows": rows,
        "decision": "PASS" if all(
            row["baseline_checker"][0] and row["candidate_checker"][0]
            for row in rows
        ) else "FAIL",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], OUTPUT, flush=True)


if __name__ == "__main__":
    main()
