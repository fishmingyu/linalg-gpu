"""E859 rotation-first gate for deleting either root CQR192 checkpoint.

This imports only the read-only d7692a21 source lock.  A candidate is timed
only after the base input plus six rotations preserve the route, the exact
n512 certificate-repair count, finiteness, and the public checker.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e859_rankdef512_structure_profile as profile


OUTPUT = ROOT / "results/e859_rankdef512_cqr192_rotation_gate_d7692a21.json"
sub = profile.sub
ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_ROUTE = sub._e154_fused_n512_route
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
PAIRS = 16


def make_root(name: str, checkpoint: int):
    source = inspect.getsource(ORIGINAL_ROOT)
    source = source.replace(
        "def _rankdef_positive384_root_split_one_sided(",
        f"def {name}(",
        1,
    )
    if checkpoint == 0:
        old = """    low = _rankdef_cqr192(
        low, ridge=1.0e-6, gram_precision="high"
    )
    operator = low_projector @ low_projector"""
        new = """    operator = low_projector @ low_projector"""
    elif checkpoint == 1:
        old = """    low = _rankdef_cqr192(
        low_projector @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    for iteration in range(3):"""
        new = """    low = low_projector @ low
    for iteration in range(3):"""
    else:
        raise ValueError(checkpoint)
    if source.count(old) != 1:
        raise RuntimeError(f"checkpoint-{checkpoint} template changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


CANDIDATES = {
    "skip_cqr192_0": make_root("e859_root_skip_cqr192_0", 0),
    "skip_cqr192_1": make_root("e859_root_skip_cqr192_1", 1),
}


@contextlib.contextmanager
def patched_root(candidate: str | None):
    sub._rankdef_positive384_root_split_one_sided = (
        ORIGINAL_ROOT if candidate is None else CANDIDATES[candidate]
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT


@torch.no_grad()
def audited_parent(data: torch.Tensor, candidate: str | None):
    audit = {"route_flags": [], "certificate_calls": 0, "n512_exact_batches": []}
    original_eigh = torch.linalg.eigh

    @functools.wraps(ORIGINAL_ROUTE)
    def route(*args, **kwargs):
        output = ORIGINAL_ROUTE(*args, **kwargs)
        audit["route_flags"].append(int(output[0]))
        return output

    @functools.wraps(ORIGINAL_CERTIFICATE)
    def certificate(*args, **kwargs):
        audit["certificate_calls"] += 1

        @functools.wraps(original_eigh)
        def eigh(matrix, *eigh_args, **eigh_kwargs):
            if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
                audit["n512_exact_batches"].append(int(matrix.shape[0]))
            return original_eigh(matrix, *eigh_args, **eigh_kwargs)

        torch.linalg.eigh = eigh
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            torch.linalg.eigh = original_eigh

    sub._e154_fused_n512_route = route
    sub._e204_certify_rankdef512_output = certificate
    try:
        with patched_root(candidate):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e154_fused_n512_route = ORIGINAL_ROUTE
        sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
        torch.linalg.eigh = original_eigh
    return output, audit


@torch.no_grad()
def parent(data: torch.Tensor, candidate: str | None):
    with patched_root(candidate):
        return sub.custom_kernel(data)


def exact_rows(audit: dict) -> int:
    return sum(audit["n512_exact_batches"])


@torch.no_grad()
def rotation_gate(candidate: str):
    rows = []
    seed_specs = [("base", profile.DECLARED_SEED)] + [
        (str(rotation), _combine(profile.DECLARED_SEED, rotation))
        for rotation in ROTATIONS
    ]
    for label, declared_seed in seed_specs:
        data = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(declared_seed),
            "rankdef",
        )
        baseline_output, baseline_audit = audited_parent(data, None)
        candidate_output, candidate_audit = audited_parent(data, candidate)
        baseline_checker = list(check_implementation(data, baseline_output))
        candidate_checker = list(check_implementation(data, candidate_output))
        finite = bool(
            torch.isfinite(candidate_output[0]).all().item()
            and torch.isfinite(candidate_output[1]).all().item()
        )
        route_parity = (
            baseline_audit["route_flags"] == candidate_audit["route_flags"]
            and baseline_audit["certificate_calls"]
            == candidate_audit["certificate_calls"]
        )
        fallback_parity = (
            baseline_audit["n512_exact_batches"]
            == candidate_audit["n512_exact_batches"]
        )
        passed = bool(
            baseline_checker[0]
            and candidate_checker[0]
            and finite
            and route_parity
            and fallback_parity
        )
        row = {
            "label": label,
            "declared_seed": declared_seed,
            "evaluator_seed": benchmark_input_seed(declared_seed),
            "baseline_checker": baseline_checker,
            "candidate_checker": candidate_checker,
            "candidate_finite": finite,
            "baseline_audit": baseline_audit,
            "candidate_audit": candidate_audit,
            "baseline_exact_rows": exact_rows(baseline_audit),
            "candidate_exact_rows": exact_rows(candidate_audit),
            "route_parity": route_parity,
            "fallback_parity": fallback_parity,
            "passed": passed,
        }
        rows.append(row)
        print(candidate, row, flush=True)
        del data, baseline_output, candidate_output
        if not passed:
            break
    return {
        "rows": rows,
        "passed": len(rows) == len(seed_specs) and all(row["passed"] for row in rows),
    }


@torch.no_grad()
def paired_parent(data: torch.Tensor, candidate: str):
    for arm in (None, candidate, candidate, None):
        output = parent(data, arm)
        del output
    torch.cuda.synchronize()
    baseline_samples = []
    candidate_samples = []
    savings = []
    for pair in range(PAIRS):
        arms = (("baseline", None), ("candidate", candidate))
        if pair & 1:
            arms = tuple(reversed(arms))
        local = {}
        for label, arm in arms:
            value = profile.elapsed(lambda arm=arm: parent(data, arm))
            local[label] = value
            (baseline_samples if label == "baseline" else candidate_samples).append(value)
        savings.append(local["baseline"] - local["candidate"])
        print(candidate, "pair", pair, local, "saving", savings[-1], flush=True)
    return {
        "pairs": PAIRS,
        "baseline_median_ms": statistics.median(baseline_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "baseline_samples_ms": baseline_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    start = profile.environment("start")
    result = {
        "experiment": "E859 rankdef512 root CQR192 single-checkpoint rotation-first deletion",
        "source_lock": str(profile.SOURCE),
        "source_sha256": profile.EXPECTED_HASH,
        "environment_start": start,
        "rotations": ["base", *ROTATIONS],
        "candidates": {},
        "submission_modified": False,
    }
    for candidate in CANDIDATES:
        gate = rotation_gate(candidate)
        record = {"rotation_gate": gate, "paired_parent": None}
        if gate["passed"]:
            data = profile.make_data()
            record["paired_parent"] = paired_parent(data, candidate)
            del data
        record["decision"] = (
            "survives rotation and fallback-parity gate"
            if gate["passed"]
            else "close: checker/finite/route/exact-fallback parity failure"
        )
        result["candidates"][candidate] = record
    result["environment_finish"] = profile.environment("finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        name: {
            "rotation_passed": row["rotation_gate"]["passed"],
            "tested_rows": len(row["rotation_gate"]["rows"]),
            "failure": next(
                (item for item in row["rotation_gate"]["rows"] if not item["passed"]),
                None,
            ),
            "paired_parent": row["paired_parent"],
            "decision": row["decision"],
        }
        for name, row in result["candidates"].items()
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
