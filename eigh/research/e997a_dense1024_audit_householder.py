"""E997a: fresh dense1024 audit and early-root CQR -> Householder screen.

No CUDA stream or timing-event API is used.  All timing is synchronized wall
clock on the default queue.  The candidate replaces the only remaining early
root CQR512 checkpoint with the existing fixed-shape n1024x512 reduced
Householder QR; all final complete-QR, leaf, boundary, Newton, and certificate
work remains unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_SHA = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e997a_dense1024_audit_householder_e33fa851.json"
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize512


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 75342 if global_seed is None else _combine(75342, global_seed)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    )


def synchronized_elapsed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - begin) * 1e3
    return elapsed, output


def measure(function, repeats=12):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        elapsed, output = synchronized_elapsed(function)
        samples.append(elapsed)
        del output
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


def paired_measure(baseline, candidate, pairs=24):
    baseline(); candidate(); candidate(); baseline(); torch.cuda.synchronize()
    old, new = [], []
    for index in range(pairs):
        calls = ((baseline, old), (candidate, new))
        if index & 1:
            calls = tuple(reversed(calls))
        for function, samples in calls:
            elapsed, output = synchronized_elapsed(function)
            samples.append(elapsed)
            del output
    savings = [a - b for a, b in zip(old, new)]
    return {
        "baseline_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


@contextlib.contextmanager
def early_householder_candidate():
    calls = {"count": 0}

    @torch.no_grad()
    def householder(matrix, **_kwargs):
        calls["count"] += 1
        if tuple(matrix.shape[1:]) != (1024, 512):
            raise RuntimeError(f"unexpected CQR shape {matrix.shape}")
        return sub.compact_wy_orthogonalize_1024x384(
            None,
            matrix.contiguous(),
            complete=False,
            newton_steps=0,
            paired_replay="first",
        )

    sub._e084_cholesky_orthonormalize512 = householder
    try:
        yield calls
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL_CQR


@torch.no_grad()
def candidate_parent(data):
    with early_householder_candidate() as calls:
        output = sub.custom_kernel(data)
    if calls["count"] != 1:
        raise RuntimeError(f"expected one root CQR, got {calls}")
    return output


@torch.no_grad()
def capture_root_cqr(data):
    captured = []

    def wrapper(matrix, **kwargs):
        captured.append((matrix.clone(), dict(kwargs)))
        return ORIGINAL_CQR(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize512 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL_CQR
    if len(captured) != 1:
        raise RuntimeError(f"expected one captured CQR, got {len(captured)}")
    return captured[0]


@contextlib.contextmanager
def nested_audit():
    names = (
        "_e094_fused_n1024_route",
        "_dense_1024_specialized",
        "dense512_manual_eigh",
        "spectral_split_fast_cholesky",
        "_asymmetric_split_finish",
        "_e084_cholesky_orthonormalize512",
        "_e084_cholesky_orthonormalize256",
        "_e189_fused_n1024_lanczos3",
        "_e192_fused_n512_lanczos5",
        "_e507_dense1024_leaf_eigh_skip_newton",
        "repair_twisted256_adjacent",
        "_tensor_wy_backtransform_saved_",
        "_e204_rankdef_n96_eigh",
        "_certify_eigh_output",
    )
    originals = {}
    records = []
    state = {"depth": 0, "sequence": 0}

    for name in names:
        if not hasattr(sub, name):
            continue
        original = getattr(sub, name)
        originals[name] = original

        def make_wrapper(local_name, local_original):
            def wrapper(*args, **kwargs):
                shape = None
                if args and isinstance(args[0], torch.Tensor):
                    shape = list(args[0].shape)
                depth = state["depth"]
                sequence = state["sequence"]
                state["sequence"] += 1
                torch.cuda.synchronize()
                begin = time.perf_counter()
                state["depth"] += 1
                try:
                    result = local_original(*args, **kwargs)
                finally:
                    state["depth"] -= 1
                torch.cuda.synchronize()
                records.append(
                    {
                        "sequence": sequence,
                        "depth": depth,
                        "name": local_name,
                        "shape": shape,
                        "milliseconds": (time.perf_counter() - begin) * 1e3,
                    }
                )
                return result

            return wrapper

        setattr(sub, name, make_wrapper(name, original))
    try:
        yield records
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)


@torch.no_grad()
def main():
    if digest() != EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    baseline_timing = measure(lambda: sub.custom_kernel(data), repeats=12)
    with nested_audit() as records:
        # Python wrapping changes call identities and can trigger one-time
        # framework setup.  Warm the exact instrumented graph, then retain
        # only the second source-locked traversal.
        warm_output = sub.custom_kernel(data)
        del warm_output
        torch.cuda.synchronize()
        records.clear()
        elapsed, audited_output = synchronized_elapsed(
            lambda: sub.custom_kernel(data)
        )
    audit_checker = list(check_implementation(data, audited_output))
    del audited_output

    root_input, root_kwargs = capture_root_cqr(data)
    cqr_output = ORIGINAL_CQR(root_input, **root_kwargs)
    householder_output = sub.compact_wy_orthogonalize_1024x384(
        None,
        root_input.contiguous(),
        complete=False,
        newton_steps=0,
        paired_replay="first",
    )
    overlap = cqr_output.mT @ householder_output
    singular = torch.linalg.svdvals(overlap)
    cqr_gram = cqr_output.mT @ cqr_output
    hh_gram = householder_output.mT @ householder_output
    identity = torch.eye(512, device=data.device)
    stage = {
        "input_shape": list(root_input.shape),
        "cqr": measure(lambda: ORIGINAL_CQR(root_input, **root_kwargs), 16),
        "householder": measure(
            lambda: sub.compact_wy_orthogonalize_1024x384(
                None,
                root_input.contiguous(),
                complete=False,
                newton_steps=0,
                paired_replay="first",
            ),
            16,
        ),
        "subspace_min_singular": float(singular.amin().item()),
        "subspace_median_min_singular": float(
            singular.amin(dim=1).median().item()
        ),
        "cqr_orth_l1_max": float(
            (cqr_gram - identity).abs().sum(dim=1).amax().item()
        ),
        "householder_orth_l1_max": float(
            (hh_gram - identity).abs().sum(dim=1).amax().item()
        ),
    }
    del cqr_output, householder_output, overlap, singular, cqr_gram, hh_gram

    candidate_output = candidate_parent(data)
    candidate_checker = list(check_implementation(data, candidate_output))
    del candidate_output
    parent = paired_measure(
        lambda: sub.custom_kernel(data),
        lambda: candidate_parent(data),
        pairs=24,
    )

    rotations = []
    if candidate_checker[0] and parent["paired_saving_median_ms"] >= 0.4:
        for seed in (17, 5907):
            local = matrix_for(seed)
            output = candidate_parent(local)
            checker = list(check_implementation(local, output))
            rotations.append({"global_seed": seed, "checker": checker})
            del local, output

    decision = (
        "GO"
        if candidate_checker[0]
        and parent["paired_saving_median_ms"] >= 0.4
        and parent["wins"] >= 16
        and len(rotations) == 2
        and all(row["checker"][0] for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E997a dense1024 audit + early-root Householder QR",
        "submission_sha256": EXPECTED_SHA,
        "source_unchanged": digest() == EXPECTED_SHA,
        "baseline_wall": baseline_timing,
        "nested_audit_wall_ms": elapsed,
        "nested_audit_checker": audit_checker,
        "nested_calls": sorted(records, key=lambda row: row["sequence"]),
        "stage": stage,
        "candidate_checker": candidate_checker,
        "parent24": parent,
        "rotations": rotations,
        "decision": decision,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
