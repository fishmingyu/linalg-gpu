"""E1410: localize and repair rankdef zero clusters inside 256 leaves."""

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
OUTPUT = ROOT / "results/e1410_rankdef_leaf_zero_cluster.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def gram_errors(vectors):
    n = vectors.shape[-1]
    gram = vectors.mT @ vectors
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    return gram.abs().sum(dim=-2).amax(dim=-1)


@torch.no_grad()
def leaf_solver(leaves, repair):
    values, vectors = sub._e208_dense1024_leaf_eigh(leaves)
    before = gram_errors(vectors)
    counts = []
    if repair:
        vectors = vectors.clone()
        for row in range(leaves.shape[0]):
            scale = values[row].abs().amax().clamp_min(1.0e-30)
            zero = values[row].abs() < 1.0e-5 * scale
            count = int(zero.sum().item())
            counts.append(count)
            if count < 2:
                continue
            zero_indices = torch.nonzero(zero, as_tuple=False).flatten()
            positive_indices = torch.nonzero(~zero, as_tuple=False).flatten()
            zero_q = vectors[row:row + 1].index_select(2, zero_indices)
            if positive_indices.numel():
                positive_q = vectors[row:row + 1].index_select(
                    2, positive_indices
                )
                zero_q -= positive_q @ (positive_q.mT @ zero_q)
            zero_q = torch.linalg.qr(zero_q, mode="reduced")[0]
            vectors[row:row + 1, :, zero_indices] = zero_q
    else:
        for row in range(leaves.shape[0]):
            scale = values[row].abs().amax().clamp_min(1.0e-30)
            counts.append(int((values[row].abs() < 1.0e-5 * scale).sum().item()))
    after = gram_errors(vectors)
    CAPTURES.append({
        "zero_counts": counts,
        "gram_before": [float(x) for x in before.cpu()],
        "gram_after": [float(x) for x in after.cpu()],
        "leaf_checker": list(check_implementation(leaves, (vectors, values))),
    })
    return values, vectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    data = exact[profiles.index("rankdef"):profiles.index("rankdef") + 1]
    rows = []
    for repair in (False, True):
        CAPTURES.clear()
        sub._e507_dense1024_leaf_eigh_skip_newton = (
            lambda leaves, local=repair: leaf_solver(leaves, local)
        )
        try:
            with candidate_policy(False):
                output = owned.candidate(data, 20, 22, False)
            row = {
                "repair": repair,
                "checker": list(check_implementation(data, output)),
                "leaf": CAPTURES.copy(),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "repair": repair,
                "checker": [False, "exception"],
                "leaf": CAPTURES.copy(),
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1410 rankdef zero-cluster leaf repair",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
