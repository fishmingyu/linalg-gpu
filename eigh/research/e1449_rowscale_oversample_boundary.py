"""E1449: close the last rowscale residual of the unified p=2/range=2 DAG."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1442_band_child_boundary_ablation import boundary_mode
from research.e1448_oversampling_seed_modes import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1449_rowscale_oversample_boundary.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    indices = [i for i, value in enumerate(profiles) if value == "rowscale"]
    data = exact.index_select(
        0, torch.tensor(indices, device=exact.device)
    ).contiguous()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for boundary in ("identity", "owned", "system"):
            for oversample in (1, 2, 4, 8, 16):
                for iterations in (1, 2, 3):
                    try:
                        # The inner context installs identity boundary, so
                        # install the requested diagnostic boundary after it.
                        with candidate_policy(
                            oversample, iterations, "identity"
                        ), boundary_mode(boundary):
                            output = owned.candidate(data, 20, 22, False)
                        checker = list(check_implementation(data, output))
                        error = None
                    except Exception as caught:
                        torch.cuda.synchronize()
                        checker = [False, "exception"]
                        error = repr(caught)
                    row = {
                        "boundary": boundary,
                        "oversample": oversample,
                        "iterations": iterations,
                        "checker": checker,
                        "error": error,
                    }
                    rows.append(row)
                    print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1449 rowscale oversample boundary",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
