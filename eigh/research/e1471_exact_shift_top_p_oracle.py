"""E1471: exact-lambda_min oracle for deciding whether top-p power is viable."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp
from research.e1463_child_sign_precision import child_precision
from research.e1465_owned_complete_qr import (
    build_root_complete, build_child_complete,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1471_exact_shift_top_p_oracle.json"
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_QR = torch.linalg.qr
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def top_p_rotation(matrix, iterations, random_seed):
    batch, width, _ = matrix.shape
    rank = 512 if width == 528 else 256
    p = width - rank
    exact_values = ORIGINAL_EIGH(matrix)[0]
    shift = -exact_values[:, 0] + 1.0e-5 * (
        exact_values[:, -1] - exact_values[:, 0]
    )
    identity = torch.eye(width, device=matrix.device, dtype=matrix.dtype)
    identity = identity.expand(batch, -1, -1)
    operator = matrix + shift[:, None, None] * identity
    if random_seed:
        generator = torch.Generator(device=matrix.device)
        generator.manual_seed(20260706 + width)
        high = torch.randn(
            (batch, width, p), device=matrix.device, dtype=matrix.dtype,
            generator=generator,
        ) / math.sqrt(float(width))
    else:
        high = identity[:, :, rank:].clone()
    for _ in range(iterations):
        high = operator @ high
        high = ORIGINAL_QR(high, mode="reduced")[0]
    full = ORIGINAL_QR(high, mode="complete")[0]
    rotation = torch.cat((full[:, :, p:], full[:, :, :p]), dim=2)
    values = torch.zeros((batch, width), device=matrix.device,
                         dtype=matrix.dtype)
    return values, rotation


@contextmanager
def rr_mode(root_iterations, child_iterations, random_seed):
    def eigh(matrix, *args, **kwargs):
        width = matrix.shape[-1]
        if width == 528 and root_iterations is not None:
            return top_p_rotation(matrix, root_iterations, random_seed)
        if width == 264 and child_iterations is not None:
            return top_p_rotation(matrix, child_iterations, random_seed)
        return ORIGINAL_EIGH(matrix, *args, **kwargs)
    torch.linalg.eigh = eigh
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    root = build_root_complete("owned")
    child = build_child_complete("ieee")
    configs = []
    for random_seed in (False, True):
        for iterations in (4, 8, 16, 32):
            configs.extend(((iterations, None, random_seed),
                            (None, iterations, random_seed),
                            (iterations, iterations, random_seed)))
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for root_iterations, child_iterations, random_seed in configs:
            try:
                with rr_mode(root_iterations, child_iterations, random_seed), \
                     child_precision(child), child_exp.candidate(
                         root, random_mask, parent_codes, 8, 2, 2.0
                     ):
                    output = child_exp.owned.candidate(exact, 20, 22, False)
                whole = list(check_implementation(exact, output))
                groups = []
                for profile in sorted(set(profiles)):
                    indices = torch.tensor(
                        [i for i, value in enumerate(profiles)
                         if value == profile], device=exact.device,
                    )
                    groups.append({
                        "profile": profile,
                        "checker": list(check_implementation(
                            exact.index_select(0, indices),
                            (output[0].index_select(0, indices),
                             output[1].index_select(0, indices)),
                        )),
                    })
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole, groups, error = [False, "exception"], [], repr(caught)
            row = {"root_power": root_iterations,
                   "child_power": child_iterations,
                   "random_seed": random_seed,
                   "whole_checker": whole,
                   "profile_checks": groups, "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1471 exact shift top-p oracle",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
