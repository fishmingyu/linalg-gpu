"""E1400: oracle-center recursive split with delocalized DCT range seeds."""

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
OUTPUT = ROOT / "results/e1400_oracle_dct_seed.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
CAPTURES = []


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def dct_seed(matrix, rank):
    n = matrix.shape[-1]
    rows = torch.arange(n, device=matrix.device, dtype=torch.float32)[:, None] + 0.5
    columns = torch.arange(rank, device=matrix.device, dtype=torch.float32)[None, :]
    seed = torch.cos(math.pi * rows * columns / float(n))
    seed.mul_(math.sqrt(2.0 / float(n)))
    seed[:, 0].mul_(math.sqrt(0.5))
    return seed.expand(matrix.shape[0], -1, -1).clone()


def build_dct_split():
    source = inspect.getsource(ORIGINAL_SPLIT)
    source = source.replace(
        "def spectral_split_fast_cholesky (",
        "def e1400_spectral_split_dct (",
        1,
    )
    anchor = "eye [:,:,:rank ].clone ()"
    if source.count(anchor) != 2:
        raise RuntimeError("range seed anchors changed")
    source = source.replace(anchor, "dct_seed (matrix ,rank )", 1)
    namespace = dict(sub.__dict__)
    namespace["dct_seed"] = dct_seed
    exec(source, namespace)
    return namespace["e1400_spectral_split_dct"]


DCT_SPLIT = build_dct_split()


@contextmanager
def split_policy(*, dct, highest):
    base = DCT_SPLIT if dct else ORIGINAL_SPLIT

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        if highest:
            torch.set_float32_matmul_precision("highest")
        try:
            basis, children = base(matrix, *args, **kwargs)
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
    for label, dct, highest in (
        ("identity_high", False, False),
        ("dct_high", True, False),
        ("dct_highest", True, True),
    ):
        cases = []
        for profile in ("band", "psd", "spectrum", "rankdef", "rowscale"):
            index = profiles.index(profile)
            data = exact[index:index + 1].contiguous()
            CAPTURES.clear()
            try:
                with split_policy(dct=dct, highest=highest):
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
            print(json.dumps({"variant": label, **row}, indent=2), flush=True)
        rows.append({"variant": label, "cases": cases})
    result = {
        "experiment": "E1400 oracle center plus DCT range seed",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
