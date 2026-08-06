"""E1431: isolate the rowscale batch-dependent n1024 root split failure."""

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
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1431_rowscale_root_batch_diagnostic.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_ROOT_COMPLETE = sub.compact_wy_orthogonalize_1024x384
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def root_range_stats(matrix, low, q_full):
    rank = low.shape[-1]
    q_low = q_full[:, :, :rank]
    projected = q_low @ (q_low.mT @ matrix @ q_low)
    residual = matrix @ q_low - projected
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    low_gram = low.mT @ low
    low_gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    completed = split_stats(matrix, q_full)
    completed["raw_low_gram_row_l1"] = [
        float(x) for x in low_gram.abs().sum(dim=1).amax(dim=1).cpu()
    ]
    completed["raw_low_subspace_residual_row_l1_relative"] = [
        float(x) for x in (
            residual.abs().sum(dim=1).amax(dim=1) / scale
        ).cpu()
    ]
    return completed, q_low


@contextmanager
def candidate_policy(root_mode, captures):
    policy.ROOT_RANDOM = False
    policy.CHILD_RANDOM = False

    def root_complete(module, matrix, **kwargs):
        # A system full QR is diagnostic-only.  It measures the subspace carried
        # by the raw range independently from the owned complete-QR replay.
        q_system = torch.linalg.qr(matrix, mode="complete")[0]
        if root_mode == "owned":
            q_result = ORIGINAL_ROOT_COMPLETE(module, matrix, **kwargs)
        elif root_mode == "system":
            q_result = q_system
        else:
            raise ValueError(root_mode)
        captures.append({
            "raw_low": matrix.detach().clone(),
            "system_q_low": q_system[:, :, :matrix.shape[-1]].detach().clone(),
            "system": root_range_stats(CURRENT_ROOT_MATRIX, matrix, q_system)[0],
            "returned": root_range_stats(CURRENT_ROOT_MATRIX, matrix, q_result)[0],
        })
        return q_result

    def split_wrapper(matrix, *args, **kwargs):
        global CURRENT_ROOT_MATRIX
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            if matrix.shape[-1] == 1024:
                CURRENT_ROOT_MATRIX = matrix
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub.compact_wy_orthogonalize_1024x384 = root_complete
    sub._lapack_active256_complete = (
        lambda matrix: torch.linalg.qr(matrix, mode="complete")[0]
    )
    sub.spectral_split_fast_cholesky = split_wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL_ROOT_COMPLETE
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def run(data, root_mode):
    captures = []
    try:
        with candidate_policy(root_mode, captures):
            output = owned.candidate(data, 20, 22, False)
        error = None
    except Exception as caught:
        torch.cuda.synchronize()
        output = None
        error = repr(caught)
    return output, captures, error


def checker(data, output, error):
    if output is None:
        return [False, "exception", error]
    return list(check_implementation(data, output))


@torch.no_grad()
def principal_comparison(batch_capture, single_captures):
    rows = []
    for index, single in enumerate(single_captures):
        batch_q = batch_capture["system_q_low"][index:index + 1]
        single_q = single["system_q_low"]
        overlap = batch_q.mT @ single_q
        singular = torch.linalg.svdvals(overlap)
        raw_batch = batch_capture["raw_low"][index:index + 1]
        raw_single = single["raw_low"]
        rows.append({
            "row": index,
            "raw_low_max_abs_difference": float(
                (raw_batch - raw_single).abs().amax().cpu()
            ),
            "minimum_principal_cosine": float(singular.amin().cpu()),
            "one_minus_minimum_principal_cosine": float(
                (1.0 - singular.amin()).cpu()
            ),
        })
    return rows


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
    sub._e204_rankdef_n96_eigh = identity_boundary
    try:
        batch_output, batch_owned_captures, batch_owned_error = run(
            data, "owned"
        )
        system_output, batch_system_captures, batch_system_error = run(
            data, "system"
        )
        singles = []
        for index in range(data.shape[0]):
            local = data[index:index + 1].contiguous()
            output, captures, error = run(local, "owned")
            singles.append({
                "checker": checker(local, output, error),
                "capture": captures[0],
            })
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1431 rowscale root batch diagnostic",
        "submission_sha256": EXPECTED,
        "rowscale_count": len(indices),
        "batch_owned_checker": checker(
            data, batch_output, batch_owned_error
        ),
        "batch_system_checker": checker(
            data, system_output, batch_system_error
        ),
        "batch_owned_root": batch_owned_captures[0]["returned"],
        "batch_owned_raw_system_root": batch_owned_captures[0]["system"],
        "batch_system_root": batch_system_captures[0]["returned"],
        "single_checkers": [row["checker"] for row in singles],
        "single_owned_roots": [row["capture"]["returned"] for row in singles],
        "single_raw_system_roots": [row["capture"]["system"] for row in singles],
        "batch_vs_single_range": principal_comparison(
            batch_owned_captures[0], [row["capture"] for row in singles]
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


CURRENT_ROOT_MATRIX = None


if __name__ == "__main__":
    main()
