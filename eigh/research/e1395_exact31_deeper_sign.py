"""E1395: test whether deeper matrix-sign convergence repairs exact31 Q."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1395_exact31_deeper_sign.json"
CONFIGS = (
    (6, 8, True),
    (8, 10, True),
    (10, 12, True),
    (12, 14, True),
    (8, 10, False),
    (10, 12, False),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, root_sign, child_sign, low_precision_sign):
    root_calls = 0
    child_calls = 0

    def root_orthogonalize(matrix, **kwargs):
        nonlocal root_calls
        kwargs["gram_precision"] = "highest" if root_calls == 0 else "high"
        root_calls += 1
        return sub._e1074_cholesky_orthonormalize512_pdl(matrix, **kwargs)

    def child_orthogonalize(matrix, **kwargs):
        nonlocal child_calls
        kwargs["gram_precision"] = "highest" if child_calls == 0 else "high"
        child_calls += 1
        return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)

    return sub.dense512_manual_eigh(
        data,
        root_sign=root_sign,
        root_range=6,
        root_reorth=3,
        child_sign=child_sign,
        child_range=8,
        child_reorth=8,
        boundary=48,
        root_lanczos=3,
        child_lanczos=5,
        power_range=False,
        child_power_range=False,
        final_newton_steps=1,
        leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
        boundary_eigh_fn=sub._e204_rankdef_n96_eigh,
        root_orthogonalize_fn=root_orthogonalize,
        child_orthogonalize_fn=child_orthogonalize,
        root_lanczos_stats_fn=sub._e189_fused_n1024_lanczos3,
        child_lanczos_stats_fn=sub._e192_fused_n512_lanczos5,
        root_low_precision_sign=low_precision_sign,
        child_low_precision_sign=low_precision_sign,
        root_asymmetric_high_iterations=1,
        root_asymmetric_direct_complement=False,
        root_asymmetric_normalize_high=True,
        root_asymmetric_complete_qr=True,
        root_asymmetric_skip_final_low_cqr=True,
        child_asymmetric_high_iterations=0,
        child_asymmetric_direct_complement=True,
        child_asymmetric_normalize_high=False,
        child_asymmetric_complete_qr=True,
        child_asymmetric_skip_final_low_cqr=True,
    )


@torch.no_grad()
def elapsed(data, config):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = candidate(data, *config); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = screen.exact_input_and_profiles()
    rows = []
    for config in CONFIGS:
        try:
            output = candidate(exact, *config)
            complete = list(check_implementation(exact, output))
            groups = []
            for profile in sorted(set(profiles)):
                indices = torch.tensor(
                    [i for i, value in enumerate(profiles) if value == profile],
                    device=exact.device,
                )
                groups.append({
                    "profile": profile,
                    "checker": list(check_implementation(
                        exact.index_select(0, indices),
                        (output[0].index_select(0, indices),
                         output[1].index_select(0, indices)),
                    )),
                    "finite": bool(
                        torch.isfinite(output[0].index_select(0, indices)).all()
                        and torch.isfinite(output[1].index_select(0, indices)).all()
                    ),
                })
            samples = [elapsed(exact, config) for _ in range(5)]
            row = {
                "root_sign": config[0],
                "child_sign": config[1],
                "low_precision_sign": config[2],
                "complete_checker": complete,
                "profile_checks": groups,
                "timing_median_ms": statistics.median(samples),
                "timing_samples_ms": samples,
                "error": None,
            }
            del output
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "root_sign": config[0],
                "child_sign": config[1],
                "low_precision_sign": config[2],
                "complete_checker": [False, "exception"],
                "profile_checks": [],
                "timing_median_ms": None,
                "timing_samples_ms": [],
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1395 exact31 deeper sign convergence",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
