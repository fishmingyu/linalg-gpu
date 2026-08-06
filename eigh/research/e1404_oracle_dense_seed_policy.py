"""E1404: full recursive candidate with root/child dense-seed policies."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1397_exact31_oracle_median_center import exact_stats
from research.e1398_oracle_split_phase_diagnostic import split_stats


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1404_oracle_dense_seed_policy.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
CAPTURES = []
ROOT_RANDOM = False
CHILD_RANDOM = False
SEEDS = {}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def policy_seed(matrix, rank):
    use_random = ROOT_RANDOM if matrix.shape[-1] == 1024 else CHILD_RANDOM
    if not use_random:
        return torch.eye(
            matrix.shape[-1], device=matrix.device, dtype=matrix.dtype
        )[None, :, :rank].expand(matrix.shape[0], -1, -1).clone()
    key = (matrix.device.index, matrix.shape[0], matrix.shape[-1], rank)
    seed = SEEDS.get(key)
    if seed is None:
        generator = torch.Generator(device=matrix.device)
        generator.manual_seed(20260706 + matrix.shape[-1])
        seed = torch.randn(
            (matrix.shape[0], matrix.shape[-1], rank), device=matrix.device,
            dtype=matrix.dtype, generator=generator,
        ) / math.sqrt(float(matrix.shape[-1]))
        SEEDS[key] = seed
    return seed.clone()


def build_policy_split():
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        "def spectral_split_fast_cholesky (",
        "def e1404_spectral_split_policy (",
        1,
    )
    anchor = "eye [:,:,:rank ].clone ()"
    if source.count(anchor) != 2:
        raise RuntimeError("range seed anchors changed")
    source = source.replace(anchor, "policy_seed (matrix ,rank )", 1)
    namespace = dict(sub.__dict__)
    namespace["policy_seed"] = policy_seed
    exec(source, namespace)
    return namespace["e1404_spectral_split_policy"]


POLICY_SPLIT = build_policy_split()


@contextmanager
def split_policy(root_random, child_random):
    global ROOT_RANDOM, CHILD_RANDOM
    ROOT_RANDOM, CHILD_RANDOM = root_random, child_random

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            basis, children = POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)
        CAPTURES.append(split_stats(matrix, basis))
        return basis, children

    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    rows = []
    policies = (
        ("identity_identity", False, False),
        ("random_identity", True, False),
        ("identity_random", False, True),
        ("random_random", True, True),
    )
    for label, root_random, child_random in policies:
        cases = []
        for profile in ("band", "rowscale", "psd", "rankdef", "spectrum"):
            index = profiles.index(profile)
            data = exact[index:index + 1].contiguous()
            CAPTURES.clear()
            try:
                with split_policy(root_random, child_random):
                    output = owned.candidate(data, 20, 22, False)
                row = {
                    "profile": profile,
                    "checker": list(check_implementation(data, output)),
                    "splits": CAPTURES.copy(),
                    "finite": bool(torch.isfinite(output[0]).all() and
                                   torch.isfinite(output[1]).all()),
                    "error": None,
                }
            except Exception as error:
                torch.cuda.synchronize()
                row = {
                    "profile": profile,
                    "checker": [False, "exception"],
                    "splits": CAPTURES.copy(),
                    "finite": False,
                    "error": repr(error),
                }
            cases.append(row)
            print(json.dumps({"policy": label, **row}, indent=2), flush=True)
        rows.append({"policy": label, "cases": cases})
    OUTPUT.write_text(json.dumps({
        "experiment": "E1404 oracle dense seed root/child policy",
        "submission_sha256": EXPECTED,
        "policies": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
