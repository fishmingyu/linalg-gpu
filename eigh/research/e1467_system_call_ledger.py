"""E1467: time every remaining torch.linalg QR/EVD in the owned-complete DAG."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_exp
from research.e1463_child_sign_precision import child_precision
from research.e1465_owned_complete_qr import (
    build_root_complete, build_child_complete,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1467_system_call_ledger.json"
ORIGINAL_QR = torch.linalg.qr
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def capture(calls):
    def qr(matrix, *args, **kwargs):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = ORIGINAL_QR(matrix, *args, **kwargs); end.record()
        calls.append({"op": "qr", "shape": list(matrix.shape),
                      "mode": kwargs.get("mode", "reduced"),
                      "begin": begin, "end": end})
        return output

    def eigh(matrix, *args, **kwargs):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = ORIGINAL_EIGH(matrix, *args, **kwargs); end.record()
        calls.append({"op": "eigh", "shape": list(matrix.shape),
                      "begin": begin, "end": end})
        return output

    torch.linalg.qr = qr
    torch.linalg.eigh = eigh
    try:
        yield
    finally:
        torch.linalg.qr = ORIGINAL_QR
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def run(exact, random_mask, parent_codes, root, child):
    with child_precision(child), child_exp.candidate(
        root, random_mask, parent_codes, 8, 2, 2.0
    ):
        return child_exp.owned.candidate(exact, 20, 22, False)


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
    root = build_root_complete("owned")
    child = build_child_complete("ieee")
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    try:
        output = run(exact, random_mask, parent_codes, root, child)
        del output
        calls = []
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        with capture(calls):
            output = run(exact, random_mask, parent_codes, root, child)
        end.record(); end.synchronize(); total = float(begin.elapsed_time(end))
        del output
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    serialized = []
    for call in calls:
        serialized.append({
            key: value for key, value in call.items()
            if key not in ("begin", "end")
        } | {"elapsed_ms": float(call["begin"].elapsed_time(call["end"]))})
    result = {
        "experiment": "E1467 remaining system-call ledger",
        "submission_sha256": EXPECTED,
        "total_ms": total,
        "calls": serialized,
        "system_call_sum_ms": sum(row["elapsed_ms"] for row in serialized),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    print(json.dumps(result, indent=2), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
