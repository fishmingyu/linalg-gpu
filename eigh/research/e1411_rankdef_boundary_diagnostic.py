"""E1411: isolate rankdef orthogonality loss to the 96-wide boundary solver."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1408_oracle_profile_seed_owned_complete import candidate_policy


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1411_rankdef_boundary_diagnostic.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def system_boundary(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@torch.no_grad()
def identity_boundary(matrix):
    n = matrix.shape[-1]
    vectors = torch.eye(n, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    return vectors, matrix.diagonal(dim1=-2, dim2=-1)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    data = exact[profiles.index("rankdef"):profiles.index("rankdef") + 1]
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    for label, function in (
        ("owned", ORIGINAL_BOUNDARY),
        ("identity", identity_boundary),
        ("system", system_boundary),
    ):
        sub._e204_rankdef_n96_eigh = function
        try:
            with candidate_policy(False):
                output = owned.candidate(data, 20, 22, False)
            gram = output[0].mT @ output[0]
            gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
            row = {
                "boundary": label,
                "checker": list(check_implementation(data, output)),
                "gram_row_l1": float(gram.abs().sum(dim=-2).amax().item()),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "boundary": label,
                "checker": [False, "exception"],
                "gram_row_l1": None,
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1411 rankdef boundary diagnostic",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
