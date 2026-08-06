"""E1427: prevent tight-cluster child range collapse with CQR checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1411_rankdef_boundary_diagnostic import identity_boundary
from research.e1426_ieee_panel_complete_qr import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1427_rowscale_range_checkpoint.json"
ORIGINAL_DENSE = sub.dense512_manual_eigh
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def checkpoint_policy(child_reorth):
    def wrapper(data, **kwargs):
        kwargs["child_reorth"] = child_reorth
        kwargs["child_asymmetric_skip_final_low_cqr"] = False
        return ORIGINAL_DENSE(data, **kwargs)
    sub.dense512_manual_eigh = wrapper
    try:
        yield
    finally:
        sub.dense512_manual_eigh = ORIGINAL_DENSE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    ids = [i for i, value in enumerate(profiles) if value == "rowscale"]
    data = exact.index_select(
        0, torch.tensor(ids, device=exact.device)
    ).contiguous()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    for child_reorth in (1, 2, 4, 8):
        try:
            with candidate_policy(False), checkpoint_policy(child_reorth):
                output = owned.candidate(data, 20, 22, False)
            row = {
                "child_reorth": child_reorth,
                "checker": list(check_implementation(data, output)),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "child_reorth": child_reorth,
                "checker": [False, "exception"],
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1427 rowscale range checkpoint",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
