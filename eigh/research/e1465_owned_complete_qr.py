"""E1465: replace system root/child complete QR in the unified DAG."""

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
from research import e1457_unified_analytic_root as analytic_root_exp
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp
from research.e1463_child_sign_precision import build_child_split, child_precision
from research.e1407_owned_child_complete_qr import complete_owned
from research.e1426_ieee_panel_complete_qr import ieee_panel_complete


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1465_owned_complete_qr.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_root_complete(mode):
    root = root_exp.build_root(16, 1.2)
    if mode == "system":
        return root
    source = inspect.getsource(analytic_root_exp.analytic_root)
    name = f"root_complete_{mode}"
    source = source.replace("def analytic_root(", f"def {name}(", 1)
    source = source.replace("n // 2 + 12", "n // 2 + 16")
    source = source.replace("20260706 + n + 12", "20260706 + n + 16")
    old = 'basis = torch.linalg.qr(low, mode="complete")[0]'
    new = ('basis = sub.compact_wy_orthogonalize_1024x384('
           'None, low.contiguous(), complete=True, newton_steps=0, '
           'paired_replay="first")')
    if source.count(old) != 1:
        raise RuntimeError("root complete anchor changed")
    source = source.replace(old, new)
    namespace = dict(analytic_root_exp.__dict__)
    namespace.update(sub=sub, exact_stats=sub._e189_fused_n1024_lanczos3)
    exec(source, namespace)
    return namespace[name]


def build_child_complete(mode):
    child = build_child_split(22, 0)
    if mode == "system":
        return child
    source = inspect.getsource(child_exp.child_split)
    name = f"child_complete_{mode}"
    source = source.replace("def child_split(", f"def {name}(", 1)
    source = source.replace(
        'torch.set_float32_matmul_precision("highest")\n    for _ in range(22):',
        'torch.set_float32_matmul_precision("high")\n    for _ in range(22):',
        1,
    )
    old = 'basis = torch.linalg.qr(low, mode="complete")[0]'
    if mode == "simt":
        new = 'basis = complete_owned(low.contiguous(), "simt2_random")'
    elif mode == "ieee":
        new = 'basis = ieee_panel_complete(low.contiguous())'
    else:
        raise ValueError(mode)
    if source.count(old) != 1:
        raise RuntimeError("child complete anchor changed")
    source = source.replace(old, new)
    namespace = dict(child_exp.__dict__)
    namespace.update(complete_owned=complete_owned,
                     ieee_panel_complete=ieee_panel_complete)
    exec(source, namespace)
    return namespace[name]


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
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for root_mode in ("system", "owned"):
            root = build_root_complete(root_mode)
            for child_mode in ("system", "simt", "ieee"):
                child = build_child_complete(child_mode)
                try:
                    with child_precision(child), child_exp.candidate(
                        root, random_mask, parent_codes, 8, 2, 2.0
                    ):
                        output = child_exp.owned.candidate(
                            exact, 20, 22, False
                        )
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
                row = {"root_complete": root_mode,
                       "child_complete": child_mode,
                       "whole_checker": whole,
                       "profile_checks": groups, "error": error}
                rows.append(row)
                print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1465 owned complete QR",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
