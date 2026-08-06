"""E1416: promotion/kill sweep for shallow sign plus deeper block iteration."""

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
from research.e1414_nonoracle_center_retest import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1416_soft_filter_range_depth.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh
ORIGINAL_DENSE = sub.dense512_manual_eigh
CONFIGS = (
    (4, 6, 12, 16, 4, 4),
    (4, 6, 20, 24, 4, 4),
    (6, 8, 12, 16, 4, 4),
    (6, 8, 20, 24, 4, 4),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def range_policy(root_range, child_range, root_reorth, child_reorth):
    def wrapper(data, **kwargs):
        kwargs["root_range"] = root_range
        kwargs["child_range"] = child_range
        kwargs["root_reorth"] = root_reorth
        kwargs["child_reorth"] = child_reorth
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
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    variants = []
    for config in CONFIGS:
        root_sign, child_sign, root_range, child_range, rr, cr = config
        rows = []
        for profile in ("psd", "spectrum"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy("adaptive"), range_policy(
                    root_range, child_range, rr, cr
                ):
                    output = owned.candidate(
                        data, root_sign, child_sign, False
                    )
                row = {
                    "profile": profile,
                    "checker": list(check_implementation(data, output)),
                    "finite": bool(torch.isfinite(output[0]).all() and
                                   torch.isfinite(output[1]).all()),
                    "error": None,
                }
            except Exception as error:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "checker": [False, "exception"],
                    "finite": False,
                    "error": repr(error),
                }
            rows.append(row)
            print(json.dumps({"config": config, **row}, indent=2), flush=True)
        variants.append({"config": list(config), "profiles": rows})
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1416 soft filter range depth",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
