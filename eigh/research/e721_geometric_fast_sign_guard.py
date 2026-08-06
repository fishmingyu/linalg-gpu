"""Fast staged sign plus magnitude-boundary geometric certification."""

from __future__ import annotations

import contextlib, hashlib, inspect, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e718_geometric_staged_sign import make_sign
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL_SIGN = sub._e202_n352_symmetric_sign
ORIGINAL_CERT = sub._certify_geometric_output
FAST_SIGN = make_sign(1.90, 13, 2)
ROTATIONS = (None, 17, 5907, 99173, 20260703, 987654321, 7919, 3)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_certificate():
    source = inspect.getsource(ORIGINAL_CERT).replace(
        "def _certify_geometric_output(",
        "def e721_certify_geometric_output(", 1,
    )
    offset_anchor = (
        "torch.arange(-4, 4, device=data.device)[None, :]"
    )
    if source.count(offset_anchor) != 1:
        raise RuntimeError("certificate offset anchor changed")
    source = source.replace(
        offset_anchor,
        "torch.arange(-3, 3, device=data.device)[None, :]",
        1,
    )
    old = '''        indices = torch.cat(
            (
                negative_end[:, None] + offsets,
                positive_begin[:, None] + offsets,
            ),
            dim=1,
        ).clamp(0, n - 1)'''
    new = '''        indices = torch.cat(
            (
                negative_end[:, None] + offsets,
                positive_begin[:, None] + offsets,
            ),
            dim=1,
        ).clamp(0, n - 1)
        # The n352 leaf splits the nonzero spectrum at its magnitude median.
        # Guard that internal boundary in addition to the two zero-tail edges.
        ratio = (2.0 * torch.finfo(torch.float32).eps) ** (1.0 / 1023.0)
        magnitude_threshold = values.abs().amax(dim=1) * ratio ** 175.5
        magnitude_gap = (
            values.abs() - magnitude_threshold[:, None]
        ).abs()
        magnitude_indices = magnitude_gap.topk(
            4, dim=1, largest=False
        ).indices
        indices = torch.cat((indices, magnitude_indices), dim=1)'''
    if source.count(old) != 1:
        raise RuntimeError("certificate index anchor changed")
    source = source.replace(old, new, 1)
    if source.count("torch.eye(16, device=data.device, dtype=torch.float32)") != 1:
        raise RuntimeError("certificate eye anchor changed")
    source = source.replace(
        "torch.eye(16, device=data.device, dtype=torch.float32)",
        "torch.eye(16, device=data.device, dtype=torch.float32)", 1,
    )
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e721_certify_geometric_output"]


CERTIFICATE = build_certificate()


@contextlib.contextmanager
def patched(candidate):
    if candidate:
        sub._e202_n352_symmetric_sign = FAST_SIGN
        sub._certify_geometric_output = CERTIFICATE
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL_SIGN
        sub._certify_geometric_output = ORIGINAL_CERT


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
        production.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": candidate,
        "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    checks = []
    actual = None
    strict = True
    for rotation in ROTATIONS:
        matrix = matrix_for(rotation)
        if actual is None:
            actual = matrix
        output = parent(matrix, True)
        check = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all()
            and torch.isfinite(output[1]).all()
        )
        row = {"rotation": rotation, "check": check, "finite": finite}
        checks.append(row); print(row, flush=True)
        strict &= bool(check[0] and finite)
        if not strict:
            break
    timing = paired(actual) if strict else None
    result = {
        "experiment": "E721 geometric fast sign plus magnitude guard",
        "source_hash": source_hash(), "checks": checks, "parent32": timing,
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e721_geometric_fast_sign_guard.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
