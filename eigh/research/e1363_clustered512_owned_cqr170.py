"""E1363: use the owned n170 POTRF/TRSM in the current clustered route.

The Gram matrix and every mathematical decision remain unchanged.  Only the
factor/solve implementation inside the rank-170 CQR is replaced, so this is a
low-risk test of the 1.74 ms hotspot found by E1362.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1045_mixed512_clustered_cqr170 import candidate_cqr170
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1363_clustered512_owned_cqr170.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(enabled):
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            return candidate_cqr170(
                matrix,
                ridge=float(kwargs.get("ridge", 1.0e-6)),
                gram_precision=str(kwargs.get("gram_precision", "highest")),
            )
        return ORIGINAL_CQR(matrix, **kwargs)

    sub.cholesky_orthonormalize = wrapper if enabled else ORIGINAL_CQR
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(base, candidate, pairs):
    for function in (base, candidate, candidate, base):
        output = function()
        del output
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


def capture_rank170(data):
    captured = []

    def capture(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            captured.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL_CQR(matrix, **kwargs)

    sub.cholesky_orthonormalize = capture
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} rank-170 calls")
    return output, captured[0]


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if source_hash() != EXPECTED:
        raise RuntimeError(f"source drift: {source_hash()}")

    clustered = generate_input(
        640, 512, 0, benchmark_input_seed(770004), "clustered"
    )
    baseline, (matrix, kwargs) = capture_rank170(clustered)
    base_stage = lambda: ORIGINAL_CQR(matrix, **kwargs)
    trial_stage = lambda: candidate_cqr170(
        matrix,
        ridge=float(kwargs.get("ridge", 1.0e-6)),
        gram_precision=str(kwargs.get("gram_precision", "highest")),
    )
    q0 = base_stage()
    q1 = trial_stage()
    identity = torch.eye(170, device=q0.device)
    numerical = {
        "shape": list(matrix.shape),
        "kwargs": kwargs,
        "max_abs_difference": float((q0 - q1).abs().amax()),
        "base_orth_l1": float((q0.mT @ q0 - identity).abs().sum(1).amax()),
        "candidate_orth_l1": float((q1.mT @ q1 - identity).abs().sum(1).amax()),
    }
    del q0, q1, identity
    stage = paired(base_stage, trial_stage, 24)

    trial_clustered = parent(clustered, True)
    clustered_checker = list(check_implementation(clustered, trial_clustered))
    parent_clustered = paired(
        lambda: parent(clustered, False),
        lambda: parent(clustered, True),
        32,
    ) if clustered_checker[0] else None

    mixed = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    trial_mixed = parent(mixed, True)
    mixed_checker = list(check_implementation(mixed, trial_mixed))
    parent_mixed = paired(
        lambda: parent(mixed, False),
        lambda: parent(mixed, True),
        24,
    ) if mixed_checker[0] else None

    result = {
        "experiment": "E1363 current clustered/mixed owned rank170 CQR",
        "submission_sha256": EXPECTED,
        "baseline_checker": list(check_implementation(clustered, baseline)),
        "numerical": numerical,
        "stage": stage,
        "clustered_checker": clustered_checker,
        "clustered_parent": parent_clustered,
        "mixed_checker": mixed_checker,
        "mixed_parent": parent_mixed,
        "decision": (
            "CONTINUE_ROTATIONS"
            if clustered_checker[0]
            and mixed_checker[0]
            and parent_clustered is not None
            and parent_clustered["paired_saving_median_ms"] >= 0.10
            and parent_mixed is not None
            and parent_mixed["paired_saving_median_ms"] >= -0.03
            else "NO_GO"
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
