"""E1420: absorb SLQ median rank error with child/root boundary RR."""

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
from research import e1404_oracle_dense_seed_policy as policy
from research.e1407_owned_child_complete_qr import complete_owned
from research.e1411_rankdef_boundary_diagnostic import system_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1420_slq_boundary_rr.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def candidate_policy():
    policy.ROOT_RANDOM = False
    policy.CHILD_RANDOM = False

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = lambda local, **_: (
            sub.stochastic_lanczos_stats(local, steps=32, probes=8)
        )
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._lapack_active256_complete = lambda low: complete_owned(
        low, "simt2_random"
    )
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def root_repair(data, output, width):
    vectors, values = output
    if width == 0:
        return vectors, values
    n = data.shape[-1]
    aq = data @ vectors
    residual = (aq - vectors * values[:, None, :]).square().sum(dim=1)
    repair_rank = 2 * width
    indices = residual.topk(repair_rank, dim=-1).indices
    gather = indices[:, None, :].expand(-1, n, -1)
    window = vectors.gather(2, gather)
    projected = window.mT @ data @ window
    local_values, rotation = torch.linalg.eigh(projected)
    vectors = vectors.clone(); values = values.clone()
    vectors.scatter_(2, gather, window @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = system_boundary
    variants = []
    for width in (0, 32, 64, 96):
        rows = []
        for profile in ("psd", "rankdef", "nearrank"):
            indices = [i for i, value in enumerate(profiles) if value == profile]
            data = exact.index_select(
                0, torch.tensor(indices, device=exact.device)
            ).contiguous()
            try:
                with candidate_policy():
                    output = owned.candidate(data, 20, 22, False)
                output = root_repair(data, output, width)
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
            print(json.dumps({"root_width": width, **row}, indent=2),
                  flush=True)
        variants.append({"root_width": width, "profiles": rows})
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1420 SLQ plus boundary RR",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
