"""E1008b: remove repeated43's pre-Sylvester Newton checkpoint.

The post-Sylvester Newton remains authoritative.  Research-only and source
locked; production submission.py is never edited.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import linecache
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1008b_repeated_skip_pre_newton_7417ba4a.json"
ORIGINAL = sub.mixed_repeated_krylov_eigh
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_GUARD = sub._e908_repeated512_rotation_guard
ROTATIONS = (17, 5907, 99173, 20260703, 42424242, 314159265)


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


source = inspect.getsource(ORIGINAL).replace(
    "def mixed_repeated_krylov_eigh(",
    "def e1008b_skip_pre_newton(",
    1,
)
ANCHOR = '''    gram = vectors.mT @ vectors
    vectors = torch.baddbmm(
        vectors, vectors, gram, beta=1.5, alpha=-0.5
    )
'''
if source.count(ANCHOR) != 1:
    raise RuntimeError("pre-Sylvester Newton anchor changed")
source = source.replace(ANCHOR, "", 1)
namespace = dict(sub.__dict__)
filename = "<e1008b_repeated_skip_pre_newton>"
linecache.cache[filename] = (
    len(source), None, source.splitlines(True), filename
)
exec(compile(source, filename, "exec"), namespace)
CANDIDATE = namespace["e1008b_skip_pre_newton"]


def matrix_for(rotation: int | None = None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


def repeated_rows(data):
    return data[sub.mixed_profile_masks(data)["repeated"]].contiguous()


@contextmanager
def patched(candidate: bool):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


@torch.no_grad()
def audited_call(function, data):
    exact = {"calls": 0, "rows": 0}
    risks = []

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    def guard(projected, values):
        rotation, risk = ORIGINAL_GUARD(projected, values)
        risks.append(risk.detach().clone())
        return rotation, risk

    torch.linalg.eigh = eigh
    sub._e908_repeated512_rotation_guard = guard
    namespace["_e908_repeated512_rotation_guard"] = guard
    try:
        output = function(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._e908_repeated512_rotation_guard = ORIGINAL_GUARD
        namespace["_e908_repeated512_rotation_guard"] = ORIGINAL_GUARD
    risk_rows = sum(int(risk.sum().item()) for risk in risks)
    return output, exact, risk_rows


@torch.no_grad()
def stage(data, candidate: bool, audit: bool = False):
    function = CANDIDATE if candidate else ORIGINAL
    if audit:
        return audited_call(function, data)
    return function(data)


@torch.no_grad()
def parent(data, candidate: bool, audit: bool = False):
    def call(value):
        with patched(candidate):
            return sub.custom_kernel(value)
    if audit:
        return audited_call(call, data)
    return call(data)


def elapsed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired(function, pairs=24):
    for candidate in (False, True, True, False):
        output = function(candidate)
        del output
    samples = {False: [], True: []}
    savings = []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for candidate in order:
            row[candidate] = elapsed(
                lambda candidate=candidate: function(candidate)
            )
            samples[candidate].append(row[candidate])
        savings.append(row[False] - row[True])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": {"production": samples[False], "candidate": samples[True]},
        "paired_savings_ms": savings,
    }


def audit_record(data, candidate, function):
    output, exact, risk_rows = function(data, candidate, True)
    checker = list(check_implementation(data, output))
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    del output
    return {
        "checker": checker,
        "finite": finite,
        "exact_n512": exact,
        "repeated_risk_rows": risk_rows,
    }


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    actual, _ = matrix_for()
    repeated = repeated_rows(actual)
    stage_audit = {
        "production": audit_record(repeated, False, stage),
        "candidate": audit_record(repeated, True, stage),
    }
    stage_timing = paired(lambda candidate: stage(repeated, candidate), 24)
    stage_safe = bool(
        stage_audit["candidate"]["checker"][0]
        and stage_audit["candidate"]["finite"]
        and stage_audit["candidate"]["exact_n512"]["rows"]
            <= stage_audit["production"]["exact_n512"]["rows"]
        and stage_timing["paired_saving_median_ms"] >= 0.4
        and stage_timing["wins"] >= 18
    )
    parent_audit = None
    parent_timing = None
    rotations = []
    decision = "NO_GO_STAGE"
    if stage_safe:
        parent_audit = {
            "production": audit_record(actual, False, parent),
            "candidate": audit_record(actual, True, parent),
        }
        parent_safe = bool(
            parent_audit["candidate"]["checker"][0]
            and parent_audit["candidate"]["finite"]
            and parent_audit["candidate"]["exact_n512"]["rows"]
                <= parent_audit["production"]["exact_n512"]["rows"]
        )
        if parent_safe:
            parent_timing = paired(
                lambda candidate: parent(actual, candidate), 24
            )
            parent_safe = bool(
                parent_timing["paired_saving_median_ms"] >= 0.3
                and parent_timing["wins"] >= 18
            )
        decision = "NO_GO_PARENT"
        if parent_safe:
            for rotation in ROTATIONS:
                local, declared = matrix_for(rotation)
                production = audit_record(local, False, parent)
                candidate = audit_record(local, True, parent)
                passed = bool(
                    candidate["checker"][0]
                    and candidate["finite"]
                    and candidate["exact_n512"]["rows"]
                        <= production["exact_n512"]["rows"]
                )
                rotations.append({
                    "rotation": rotation,
                    "declared_seed": declared,
                    "production": production,
                    "candidate": candidate,
                    "passed": passed,
                })
                del local
                if not passed:
                    break
            if len(rotations) == len(ROTATIONS) and all(
                row["passed"] for row in rotations
            ):
                decision = "PROMOTE"
            else:
                decision = "NO_GO_ROTATIONS"

    result = {
        "experiment": "E1008b repeated43 skip pre-Sylvester Newton",
        "submission_sha256": observed,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "shape": list(repeated.shape),
        "mathematical_change": (
            "delete Q1=Q0(3I-Q0.TQ0)/2 before projected Sylvester; "
            "retain block-local pivot whitening, Sylvester rotation, and "
            "the authoritative post-rotation Newton"
        ),
        "theoretical_deleted_boundary_ms": 0.43347199261188507,
        "stage_audit": stage_audit,
        "stage_timing": stage_timing,
        "stage_safe": stage_safe,
        "parent_audit": parent_audit,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
