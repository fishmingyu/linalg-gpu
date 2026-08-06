"""E843 source-locked deletion of one root P^4/CQR dependency checkpoint."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import statistics

import torch

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e846_dense2048_recursive_profile as profile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e846_dense2048_root_checkpoint_delete.json"
sub = profile.sub
ORIGINAL = sub._guarded_large_eigh


@torch.no_grad()
def candidate_large(data):
    def orthogonalize_large(matrix, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=4,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=False,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_large,
        leaf_solver=sub._e503_large_dense_recursive512_leaf,
    )


@contextlib.contextmanager
def patched():
    sub._guarded_large_eigh = lambda data, low_precision_sign=True: candidate_large(data)
    try:
        yield
    finally:
        sub._guarded_large_eigh = ORIGINAL


@torch.no_grad()
def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    environment = profile.environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    candidate_output = parent(data, True)
    checker = list(check_implementation(data, candidate_output))
    baseline = lambda: parent(data, False)
    candidate = lambda: parent(data, True)
    for function in (baseline, candidate) * 3:
        output = function(); del output
    savings, aa, bb = [], [], []
    for index in range(12):
        values = [
            profile.elapsed(baseline),
            profile.elapsed(candidate),
            profile.elapsed(candidate),
            profile.elapsed(baseline),
        ]
        old = 0.5 * (values[0] + values[3])
        new = 0.5 * (values[1] + values[2])
        aa.append(old); bb.append(new); savings.append(old - new)
        print(index, values, savings[-1], flush=True)
    saving = statistics.median(savings)
    result = {
        "experiment": "E846 delete one root P4 plus CQR checkpoint",
        "source_sha256": profile.EXPECTED_HASH,
        "device": environment,
        "change": "root range_iterations 8 to 4; child and leaf unchanged",
        "checker": checker,
        "timing": {
            "baseline_median_ms": statistics.median(aa),
            "candidate_median_ms": statistics.median(bb),
            "paired_saving_median_ms": saving,
            "candidate_faster_pairs": sum(value > 0 for value in savings),
            "paired_savings_ms": savings,
        },
        "gate_ms": profile.SAVING_GATE_MS,
        "gate_passed": bool(checker[0] and saving >= profile.SAVING_GATE_MS),
        "submission_modified": False,
        "environment_finish": profile.environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
