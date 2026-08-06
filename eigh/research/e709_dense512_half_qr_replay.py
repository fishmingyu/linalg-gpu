"""Dense512 active320 QR: FP16 reflector replay with parent FP32 repair."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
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
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL_QR = sub.mixed_qr_active
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL_QR).replace(
        "def mixed_qr_active(", "def e709_half_qr_replay(", 1
    )
    source = source.replace(
        "        nodes.append((offset, v32, triangular))",
        "        nodes.append((offset, v32, v16, triangular))",
        1,
    )
    old = '''    first_replay = True
    for offset, v32, triangular in reversed(nodes):
        if offset:
            # Reverse replay preserves a block-diagonal I[:offset] prefix.
            # Never multiply or rewrite that known-zero cross rectangle.
            active = q[:, offset:, offset:]
            if first_replay:
                # Q is still identity, so V.T @ I is exactly V.T.
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active)
        else:
            active = q[:, offset:, :]
            transformed = triangular.mT @ (v32.mT @ active)
        torch.baddbmm(
            active, v32, transformed, beta=1.0, alpha=-1.0, out=active
        )
        first_replay = False
    torch.set_float32_matmul_precision(previous)
    return q
'''
    new = '''    # Reflectors were already emitted in FP16 for the trailing update.
    # Keep the identity/replay state in FP16 and cast the completed Q once;
    # the enclosing dense512 solver retains its FP32 Newton and Rayleigh pass.
    q = q.half()
    first_replay = True
    for offset, v32, v16, triangular in reversed(nodes):
        triangular16 = triangular.half()
        if offset:
            active = q[:, offset:, offset:]
            if first_replay:
                transformed = triangular16.mT @ v16.mT
            else:
                transformed = triangular16.mT @ (v16.mT @ active)
        else:
            active = q[:, offset:, :]
            transformed = triangular16.mT @ (v16.mT @ active)
        torch.baddbmm(
            active, v16, transformed, beta=1.0, alpha=-1.0, out=active
        )
        first_replay = False
    q = q.float()
    torch.set_float32_matmul_precision(previous)
    return q
'''
    if source.count(old) != 1:
        raise RuntimeError("replay source anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e709_half_qr_replay"]


CANDIDATE = build_candidate()


def selected_qr(matrix, *, complete, module=None):
    if matrix.shape == (matrix.shape[0], 512, 320) and module is None:
        return CANDIDATE(matrix, complete=complete, module=module)
    return ORIGINAL_QR(matrix, complete=complete, module=module)


@contextlib.contextmanager
def patched(candidate):
    sub.mixed_qr_active = selected_qr if candidate else ORIGINAL_QR
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL_QR


def matrix_for(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False]-row[True])
    return {
        "production_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
        "production_samples": a, "candidate_samples": b, "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    checks, actual = [], None
    strict = True
    for rotation in ROTATIONS:
        matrix = matrix_for(rotation)
        if actual is None:
            actual = matrix
        output = parent(matrix, True)
        check = check_implementation(matrix, output)
        finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        row = {"rotation": rotation, "check": check, "finite": finite}
        checks.append(row); print(row, flush=True)
        strict &= bool(check[0] and finite)
        if not strict:
            break
    timing = paired(actual) if strict else None
    result = {
        "experiment": "E709 dense512 FP16 complete-QR replay",
        "source_hash": source_hash(), "checks": checks, "parent32": timing,
        "decision": "PROMOTE" if timing and timing["saving_median_ms"] >= 0.4
        and timing["wins"] >= 24 else "NO_GO",
    }
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e709_dense512_half_qr_replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
