"""E1463: TF32 body plus IEEE tail for p8/range2 analytic children."""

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
from research import e1459_fused_root_bounds as root_exp
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1463_child_sign_precision.json"
ORIGINAL_CHILD_SPLIT = child_exp.child_split
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_child_split(tf32_steps, ieee_steps):
    source = inspect.getsource(ORIGINAL_CHILD_SPLIT)
    name = f"child_split_tf{tf32_steps}_ieee{ieee_steps}"
    source = source.replace("def child_split(", f"def {name}(", 1)
    old = '''    torch.set_float32_matmul_precision("highest")
    for _ in range(22):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
'''
    new = f'''    torch.set_float32_matmul_precision("high")
    for _ in range({tf32_steps}):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision("highest")
    for _ in range({ieee_steps}):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        sign = 0.5 * (sign + sign.mT)
'''
    if source.count(old) != 1:
        raise RuntimeError("child sign anchor changed")
    source = source.replace(old, new)
    namespace = dict(child_exp.__dict__)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def child_precision(implementation):
    child_exp.child_split = implementation
    try:
        yield
    finally:
        child_exp.child_split = ORIGINAL_CHILD_SPLIT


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
    root = root_exp.build_root(16, 1.2)
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for tf32_steps, ieee_steps in (
            (22, 0), (20, 2), (18, 4), (14, 8), (8, 14), (0, 22)
        ):
            implementation = build_child_split(tf32_steps, ieee_steps)
            try:
                with child_precision(implementation), child_exp.candidate(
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
            row = {"tf32_steps": tf32_steps, "ieee_steps": ieee_steps,
                   "whole_checker": whole, "profile_checks": groups,
                   "error": error}
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1463 child sign precision",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
