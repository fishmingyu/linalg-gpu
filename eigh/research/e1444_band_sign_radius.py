"""E1444: tighten exact-bound sign scaling to reduce band range depth."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1444_band_sign_radius.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_DENSE = sub.dense512_manual_eigh
ORIGINAL_ROOT_CQR = sub._e1074_cholesky_orthonormalize512_pdl
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_split(radius_factor):
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        "def spectral_split_fast_cholesky (",
        f"def e1444_split_radius_{str(radius_factor).replace('.', '_')} (",
        1,
    )
    anchor = "eye [:,:,:rank ].clone ()"
    if source.count(anchor) != 2 or source.count("*1.2") != 2:
        raise RuntimeError("split source anchors changed")
    source = source.replace(anchor, "policy_seed (matrix ,rank )")
    source = source.replace("*1.2", f"*{radius_factor}")
    namespace = dict(sub.__dict__)
    namespace["policy_seed"] = policy.policy_seed
    exec(source, namespace)
    return namespace[
        f"e1444_split_radius_{str(radius_factor).replace('.', '_')}"
    ]


@torch.no_grad()
def ridge2_root_cqr(matrix, **kwargs):
    return ORIGINAL_ROOT_CQR(matrix, **{**kwargs, "ridge": 2.0e-6})


@contextmanager
def candidate_policy(split, root_range):
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def dense_wrapper(data, **kwargs):
        kwargs["root_range"] = root_range
        return ORIGINAL_DENSE(data, **kwargs)

    def split_wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            return split(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub.dense512_manual_eigh = dense_wrapper
    sub._e1074_cholesky_orthonormalize512_pdl = ridge2_root_cqr
    sub._lapack_active256_complete = (
        lambda low: torch.linalg.qr(low, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = split_wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE
        sub._e1074_cholesky_orthonormalize512_pdl = ORIGINAL_ROOT_CQR
        sub.dense512_manual_eigh = ORIGINAL_DENSE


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
        for radius_factor in (1.0, 1.025, 1.05, 1.1, 1.2):
            split = build_split(radius_factor)
            for root_range in (6, 8, 10):
                for label, data in datasets:
                    try:
                        with candidate_policy(split, root_range):
                            output = owned.candidate(data, 20, 22, False)
                        checker = list(check_implementation(data, output))
                        error = None
                    except Exception as caught:
                        torch.cuda.synchronize()
                        checker = [False, "exception"]
                        error = repr(caught)
                    row = {
                        "radius_factor": radius_factor,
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
        "experiment": "E1444 band exact sign radius",
        "submission_sha256": EXPECTED,
        "cases": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
