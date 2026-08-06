"""E1459: replace exact root extrema with the fused Lanczos3 estimator."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1450_hybrid_seed_unified_exact31 as unified
from research import e1457_unified_analytic_root as analytic
from research.e1455_analytic_root_centers import PROFILE_CODE


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1459_fused_root_bounds.json"
ORIGINAL_ROOT = unified.hybrid_root
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_root(oversample, safety):
    source = inspect.getsource(analytic.analytic_root)
    name = f"analytic_root_p{oversample}_s{str(safety).replace('.', '_')}"
    source = source.replace("def analytic_root(", f"def {name}(", 1)
    source = source.replace("n // 2 + 12", f"n // 2 + {oversample}")
    source = source.replace(
        "20260706 + n + 12", f"20260706 + n + {oversample}"
    )
    if source.count("* 1.2") != 1:
        raise RuntimeError("safety anchor changed")
    source = source.replace("* 1.2", f"* {safety}")
    namespace = dict(analytic.__dict__)
    namespace["exact_stats"] = sub._e189_fused_n1024_lanczos3
    exec(source, namespace)
    return namespace[name]


@contextmanager
def root_config(root, random_mask, profile_codes):
    unified.hybrid_root = lambda matrix, _mask: root(
        matrix, random_mask, profile_codes
    )
    try:
        yield
    finally:
        unified.hybrid_root = ORIGINAL_ROOT


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    profile_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for oversample in (16, 24):
            for safety in (1.2, 1.3, 1.4):
                root = build_root(oversample, safety)
                try:
                    with root_config(root, random_mask, profile_codes):
                        output = unified.run(exact, random_mask)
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
                row = {"oversample": oversample, "safety": safety,
                       "whole_checker": whole, "profile_checks": groups,
                       "error": error}
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1459 fused root bounds",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
