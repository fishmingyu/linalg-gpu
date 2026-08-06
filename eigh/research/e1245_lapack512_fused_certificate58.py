"""E1245: reuse E1242 fused reduction for LAPACK-even's 58-column guard."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "6c26921f1e58916012e30ec1d058a339c32c9c03bc34937c911f24441068bbc2"
OUTPUT = ROOT / "results/e1245_lapack512_fused_certificate58.json"
ORIGINAL = sub._certify_eigh_output
WINDOWS = ((1, 4, -8, 9), (3, 4, -32, 9))
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def candidate_certificate(
    data,
    vectors,
    values,
    windows=(),
    *,
    adaptive_gap_count=0,
    eigen_margin=0.975,
    residual_probe_count=0,
    residual_probe_threshold=0.0,
    matrix_scale=None,
):
    if (
        data.shape[-1] == 512
        and windows == WINDOWS
        and adaptive_gap_count == 0
        and eigen_margin == 0.975
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    ):
        return sub._e1242_certify_dense1024_output(
            data, vectors, values, windows, matrix_scale
        )
    return ORIGINAL(
        data,
        vectors,
        values,
        windows,
        adaptive_gap_count=adaptive_gap_count,
        eigen_margin=eigen_margin,
        residual_probe_count=residual_probe_count,
        residual_probe_threshold=residual_probe_threshold,
        matrix_scale=matrix_scale,
    )


@contextmanager
def patched(candidate):
    sub._certify_eigh_output = candidate_certificate if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, label in order:
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    production = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(data, candidate))
    timing = paired(data)
    rotations = []
    decision = "NO_GO"
    if (
        checker[0]
        and equivalence == {"q_max_abs": 0.0, "l_max_abs": 0.0}
        and timing["median_paired_saving_ms"] >= 0.08
    ):
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            base = parent(rotated, False)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            bitwise = bool(
                torch.equal(base[0], output[0])
                and torch.equal(base[1], output[1])
            )
            rotations.append(
                {"rotation": rotation, "checker": check, "bitwise": bitwise}
            )
            if not check[0] or not bitwise:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1245 LAPACK512 fused certificate58",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
