"""E1472: replace oversampled thin system QR with CholeskyQR/CQR2.

The E1467 ledger leaves 148 ms in reduced QR of 1024x528 and 512x264
panels.  This oracle tests whether their range matrices are sufficiently
conditioned for a Gram/Cholesky/right-solve implementation before writing
owned width-528/264 kernels.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1457_unified_analytic_root as root_base
from research import e1462_shifted_oversampled_children as child_base
from research.e1407_owned_child_complete_qr import complete_owned
from research.e1426_ieee_panel_complete_qr import ieee_panel_complete
from research.e1463_child_sign_precision import child_precision
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1472_oversampled_choleskyqr_oracle.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def thin_cqr(matrix, ridges):
    """CholeskyQR passes; each ridge is relative to mean Gram diagonal."""
    result = matrix
    eye = torch.eye(matrix.shape[-1], device=matrix.device,
                    dtype=matrix.dtype).expand(matrix.shape[0], -1, -1)
    for ridge in ridges:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1)
        gram = gram + (ridge * scale)[:, None, None] * eye
        factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
        if bool((info != 0).any().item()):
            raise RuntimeError(f"Cholesky failed: {info.tolist()}")
        result = torch.linalg.solve_triangular(
            factor, result.mT, upper=False
        ).mT
    return result


def thin(matrix, config):
    if config == "system":
        return torch.linalg.qr(matrix, mode="reduced")[0]
    return thin_cqr(matrix, config)


def build_root(config):
    source = inspect.getsource(root_base.analytic_root)
    name = "root_thin_" + (config if isinstance(config, str) else
                           "_".join(str(v).replace(".", "p").replace("-", "m")
                                    for v in config))
    source = source.replace("def analytic_root(", f"def {name}(", 1)
    source = source.replace("n // 2 + 12", "n // 2 + 16")
    source = source.replace("20260706 + n + 12", "20260706 + n + 16")
    source = source.replace(
        'low = torch.linalg.qr(low, mode="reduced")[0]',
        'low = thin(low, thin_config)',
        1,
    )
    source = source.replace(
        'basis = torch.linalg.qr(low, mode="complete")[0]',
        'basis = sub.compact_wy_orthogonalize_1024x384('
        'None, low.contiguous(), complete=True, newton_steps=0, '
        'paired_replay="first")',
        1,
    )
    namespace = dict(root_base.__dict__)
    namespace.update(sub=sub, thin=thin, thin_config=config,
                     exact_stats=sub._e189_fused_n1024_lanczos3)
    exec(source, namespace)
    return namespace[name]


def build_child(config):
    source = inspect.getsource(child_base.child_split)
    name = "child_thin_" + (config if isinstance(config, str) else
                            "_".join(str(v).replace(".", "p").replace("-", "m")
                                     for v in config))
    source = source.replace("def child_split(", f"def {name}(", 1)
    source = source.replace(
        'torch.set_float32_matmul_precision("highest")\n    for _ in range(22):',
        'torch.set_float32_matmul_precision("high")\n    for _ in range(22):',
        1,
    )
    source = source.replace(
        'low = torch.linalg.qr(low, mode="reduced")[0]',
        'low = thin(low, thin_config)',
        1,
    )
    source = source.replace(
        'basis = torch.linalg.qr(low, mode="complete")[0]',
        'basis = ieee_panel_complete(low.contiguous())',
        1,
    )
    namespace = dict(child_base.__dict__)
    namespace.update(thin=thin, thin_config=config,
                     ieee_panel_complete=ieee_panel_complete,
                     complete_owned=complete_owned)
    exec(source, namespace)
    return namespace[name]


@contextmanager
def candidate(root, child, random_mask, parent_codes):
    with child_precision(child), child_base.candidate(
        root, random_mask, parent_codes, 8, 2, 2.0
    ):
        yield


@torch.no_grad()
def run(exact, root, child, random_mask, parent_codes):
    with candidate(root, child, random_mask, parent_codes):
        return child_base.owned.candidate(exact, 20, 22, False)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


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
    # First isolate root and child.  Then test both only for the strongest
    # plausible CQR2 configurations.
    c1 = (1.0e-5,)
    c2a = (1.0e-5, 1.0e-6)
    c2b = (1.0e-4, 1.0e-6)
    c2c = (1.0e-4, 1.0e-7)
    configs = [
        ("system", "system"),
        (c1, "system"), (c2a, "system"),
        (c2b, "system"), (c2c, "system"),
        ("system", c1), ("system", c2a),
        ("system", c2b), ("system", c2c),
        (c2a, c2a), (c2b, c2b), (c2c, c2c),
    ]
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    rows = []
    try:
        for root_config, child_config in configs:
            root, child = build_root(root_config), build_child(child_config)
            try:
                output = run(exact, root, child, random_mask, parent_codes)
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
                del output
                samples = [elapsed(lambda: run(
                    exact, root, child, random_mask, parent_codes
                )) for _ in range(3)] if whole[0] else []
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole, groups, samples, error = (
                    [False, "exception"], [], [], repr(caught)
                )
            row = {
                "root_thin": root_config,
                "child_thin": child_config,
                "whole_checker": whole,
                "profile_checks": groups,
                "samples_ms": samples,
                "median_ms": statistics.median(samples) if samples else None,
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    result = {
        "experiment": "E1472 oversampled CholeskyQR oracle",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
