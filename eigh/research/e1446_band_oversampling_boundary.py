"""E1446: separate oversampled-root success from child-boundary corruption."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1442_band_child_boundary_ablation import boundary_mode
from research.e1445_band_root_oversampling_oracle import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1446_band_oversampling_boundary.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    band_indices = [i for i, value in enumerate(profiles) if value == "band"]
    datasets = [("official_exact_band11", exact.index_select(
        0, torch.tensor(band_indices, device=exact.device)
    ).contiguous())]
    for batch, seed in ((4, 46453), (11, 53516), (16, 58561),
                        (16, 1016127)):
        datasets.append((
            f"band_b{batch}_s{seed}",
            generate_input(batch, 1024, 2, seed, "band"),
        ))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for boundary in ("identity", "system"):
            for oversample in (1, 2, 4, 8):
                for root_range in (2, 3, 4):
                    for label, data in datasets:
                        try:
                            with boundary_mode(boundary), candidate_policy(
                                oversample, root_range
                            ):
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
                            "root_range": root_range,
                            "dataset": label,
                            "batch": int(data.shape[0]),
                            "checker": checker,
                            "error": error,
                        }
                        rows.append(row)
                        print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1446 band oversampling boundary ablation",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
