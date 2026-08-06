"""E1405: distinguish child projector/range error from custom complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research import e1404_oracle_dense_seed_policy as policy
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1405_band_child_range_diagnostic.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ROOT_CHILDREN = []
SPLITS = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def row_l1(matrix):
    return matrix.abs().sum(dim=-2).amax(dim=-1)


@contextmanager
def capture_band():
    policy.ROOT_RANDOM = True
    policy.CHILD_RANDOM = True

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        SPLITS.append(split_stats(matrix, basis))
        if matrix.shape[-1] == 1024:
            ROOT_CHILDREN.append(children)
        return basis, children

    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def direct_child_stats(children):
    n = children.shape[-1]
    rank = n // 2
    values, vectors = torch.linalg.eigh(children)
    center = 0.5 * (values[:, rank - 1] + values[:, rank])
    radius = torch.maximum(
        (values[:, 0] - center).abs(), (values[:, -1] - center).abs()
    ) * 1.2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    sign = sub._shift_scale_symmetric(children, center, radius)
    for _ in range(22):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    projector = sub._e485_float_sign_projector(sign)
    seed = policy.policy_seed(children, rank)
    overlap_s = torch.linalg.svdvals(vectors[:, :, :rank].mT @ seed)
    sample = projector @ seed
    basis = torch.linalg.qr(sample, mode="reduced")[0]
    projected = basis.mT @ children @ basis
    residual = children @ basis - basis @ projected
    p2_error = projector @ projector - projector
    commutator = children @ projector - projector @ children
    scale = row_l1(children)
    result = []
    for index in range(children.shape[0]):
        result.append({
            "gap": float((values[index, rank] - values[index, rank - 1]).item()),
            "overlap_condition": float((overlap_s[index, 0] /
                                        overlap_s[index, -1]).item()),
            "projector_idempotency": float((row_l1(p2_error)[index] /
                                            row_l1(projector)[index]).item()),
            "projector_commutator": float((row_l1(commutator)[index] /
                                           scale[index]).item()),
            "system_qr_residual": float((row_l1(residual)[index] /
                                         scale[index]).item()),
        })
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    data = exact[profiles.index("band"):profiles.index("band") + 1]
    ROOT_CHILDREN.clear(); SPLITS.clear()
    with capture_band():
        output = owned.candidate(data, 20, 22, False)
    result = {
        "experiment": "E1405 band child range diagnostic",
        "submission_sha256": EXPECTED,
        "full_splits": SPLITS,
        "child_direct": direct_child_stats(ROOT_CHILDREN[0]),
        "output_finite": bool(torch.isfinite(output[0]).all() and
                              torch.isfinite(output[1]).all()),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
