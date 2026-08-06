"""E1007b: resident cluster2 n160 reduction-to-solve prototype.

CTA0 performs the existing packed Householder reduction.  After a cluster
barrier, both CTAs consume the resident tridiagonal and run the current
22-step/parallel-MGS solve.  Compact-WY replay remains the production tensor
path.  This tests the only uncovered >=0.4-ms dense512 boundary.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007b_n160_resident_reduce_solve_7417ba4a.json"
NAME = "e1007b_n160_resident_reduce_solve"
ORIGINAL_EIGH160 = sub._e107_eigh160
ORIGINAL_EIGH = torch.linalg.eigh


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def source():
    text = sub._paired_packed_update_source(
        sub._N160_EIGH_SOURCE, wide=True
    )
    text = text.replace("tridiagonal160_column_t512_g4", NAME, 1)
    wy_start = text.index(
        "  // Apply normalized reflectors in reverse blocks of WY_BLOCK."
    )
    store_start = text.index(
        "  // Sturm bisection emits ascending eigenvalues.", wy_start
    )
    text = text[:wy_start] + text[store_start:]
    if text.count("step < 24") != 1:
        raise RuntimeError("unexpected Sturm template")
    text = text.replace("step < 24", "step < 22", 1)
    text = sub._parallelize_n176_adjacent_mgs(text)
    # Sixteen warps own the two parity colors in the 512-thread resident CTA.
    if text.count("local_eigen += 16") != 1:
        raise RuntimeError("unexpected MGS stride template")
    text = text.replace("local_eigen += 16", "local_eigen += 32", 1)
    return text


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def candidate(children):
    batch = children.shape[0]
    vectors = torch.empty_like(children)
    values = torch.empty(children.shape[:-1], device=children.device)
    saved = torch.empty_like(children)
    timers = torch.empty((batch, 5), device=children.device, dtype=torch.int64)
    kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (children, vectors, values, saved, timers, 1.0e-4),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@torch.no_grad()
def capture_children(data):
    captured = None

    def wrapped(children):
        nonlocal captured
        captured = children.detach().clone()
        return ORIGINAL_EIGH160(children)

    sub._e107_eigh160 = wrapped
    try:
        output = sub._e083_dense512_impl(data, safe_split=False)
    finally:
        sub._e107_eigh160 = ORIGINAL_EIGH160
    if captured is None:
        raise RuntimeError("n160 children not captured")
    return output, captured


def synchronized_ms(fn):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired_stage(children, pairs=24):
    functions = {
        "production": lambda: ORIGINAL_EIGH160(children),
        "candidate": lambda: candidate(children),
    }
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = synchronized_ms(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@contextlib.contextmanager
def patched():
    sub._e107_eigh160 = candidate
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL_EIGH160


@torch.no_grad()
def parent_call(data, use_candidate):
    impl_calls = []
    exact = {"calls": 0, "rows": 0}
    original_impl = sub._e083_dense512_impl

    def impl(matrix, *args, **kwargs):
        impl_calls.append(int(matrix.shape[0]))
        return original_impl(matrix, *args, **kwargs)

    def eigh(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            exact["calls"] += 1
            exact["rows"] += int(matrix.shape[0])
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    sub._e083_dense512_impl = impl
    torch.linalg.eigh = eigh
    try:
        context = patched() if use_candidate else contextlib.nullcontext()
        with context:
            output = sub.custom_kernel(data)
    finally:
        sub._e083_dense512_impl = original_impl
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, {"impl_batch_calls": impl_calls, "exact": exact}


def parent_elapsed(data, use_candidate):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, audit = parent_call(data, use_candidate)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed, audit


def paired_parent(data, pairs=20):
    for mode in (False, True, True, False):
        output, _ = parent_call(data, mode)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings, audits = [], []
    for pair in range(pairs):
        order = (False, True) if not pair & 1 else (True, False)
        row = {}
        for mode in order:
            name = "candidate" if mode else "production"
            row[name], audit = parent_elapsed(data, mode)
            samples[name].append(row[name])
            if mode:
                audits.append(audit)
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "candidate_audits": audits,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    actual = matrix_for()
    baseline, children = capture_children(actual)
    production_leaf = ORIGINAL_EIGH160(children)
    candidate_leaf = candidate(children)
    result = {
        "experiment": "E1007b n160 resident reduction solve",
        "source_sha256": observed,
        "default_queue_only": True,
        "baseline_checker": list(check_implementation(actual, baseline)),
        "leaf_checker": {
            "production": list(check_implementation(children, production_leaf)),
            "candidate": list(check_implementation(children, candidate_leaf)),
        },
        "stage_timing": paired_stage(children, 24),
        "parent": None,
        "rotations": [],
        "decision": "NO_GO_STAGE",
    }
    del baseline, production_leaf, candidate_leaf, children
    stage = result["stage_timing"]
    if (
        result["leaf_checker"]["candidate"][0]
        and stage["paired_saving_median_ms"] > 0
        and stage["wins"] >= 18
    ):
        seed_rows = []
        for rotation in (None, 17, 5907, 99173, 20260703, 3, 42):
            data = matrix_for(rotation)
            base_output, base_audit = parent_call(data, False)
            cand_output, cand_audit = parent_call(data, True)
            checked = list(check_implementation(data, cand_output))
            row = {
                "rotation": rotation,
                "checker": checked,
                "baseline_audit": base_audit,
                "candidate_audit": cand_audit,
                "passed": bool(
                    checked[0]
                    and cand_audit["impl_batch_calls"]
                    == base_audit["impl_batch_calls"]
                    and cand_audit["exact"] == base_audit["exact"]
                ),
            }
            seed_rows.append(row)
            del data, base_output, cand_output
            if not row["passed"]:
                break
        result["rotations"] = seed_rows
        if len(seed_rows) == 7 and all(row["passed"] for row in seed_rows):
            result["parent"] = paired_parent(actual, 20)
            timing = result["parent"]
            if (
                timing["paired_saving_median_ms"] >= 0.25
                and timing["wins"] >= 15
            ):
                result["decision"] = "PROMOTE_RESEARCH"
            else:
                result["decision"] = "NO_GO_PARENT"
        else:
            result["decision"] = "NO_GO_ROTATION_OR_REPAIR"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
