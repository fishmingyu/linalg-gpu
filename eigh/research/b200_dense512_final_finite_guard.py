"""Final per-row finite guard for the E083 dense512 route.

Research only.  The normal path calls the frozen production implementation,
checks final Q/L per row, and leaves finite rows untouched.  Failed rows are
rerun through the complete dense route with the first n320 checkpoint enabled;
rows still non-finite then use exact ``torch.linalg.eigh``.  ``submission.py``
is never edited.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "01271398adc0106bc054eda26619faa6b873090ad28fd8960c9de53296954c6a"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
RESULT_PATH = ROOT / "results/b200_dense512_final_finite_guard.json"
ORIGINAL_DENSE = sub._e083_dense512
ORIGINAL_SPLIT = sub._e083_split320


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment():
    assert_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("guard audit requires the default CUDA stream")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == EXPECTED_GPU_UUID
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"GPU2 is not exclusive: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(global_seed=None):
    declared = DECLARED_SEED
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def finite_rows(vectors, values):
    return torch.isfinite(vectors).flatten(1).all(dim=1) & torch.isfinite(
        values
    ).all(dim=1)


@contextmanager
def safe_split_enabled():
    def safe_split(projected):
        return sub._e083_split320_impl(
            projected, skip_first_checkpoint=False
        )

    sub._e083_split320 = safe_split
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL_SPLIT


@torch.no_grad()
def full_safe_dense(data):
    with safe_split_enabled():
        return ORIGINAL_DENSE(data)


def make_guarded_dense(*, inject_fast_row=None, inject_safe=False):
    events = []

    @torch.no_grad()
    def guarded(data):
        vectors, values = ORIGINAL_DENSE(data)
        if inject_fast_row is not None:
            vectors = vectors.clone()
            values = values.clone()
            vectors[inject_fast_row, 0, 0] = float("nan")
        finite = finite_rows(vectors, values)
        failed = ~finite
        event = {
            "batch": int(data.shape[0]),
            "safe_rows": 0,
            "exact_rows": 0,
            "injected_fast_row": inject_fast_row,
            "injected_safe": inject_safe,
        }
        if bool(failed.any().item()):
            failed_indices = torch.nonzero(failed, as_tuple=False)[:, 0]
            safe_vectors, safe_values = full_safe_dense(
                data.index_select(0, failed_indices).contiguous()
            )
            if inject_safe:
                safe_vectors = safe_vectors.clone()
                safe_values = safe_values.clone()
                safe_vectors[0, 0, 0] = float("nan")
            safe_finite = finite_rows(safe_vectors, safe_values)
            still_failed = ~safe_finite
            event["safe_rows"] = int(failed_indices.numel())
            if bool(still_failed.any().item()):
                exact_local = torch.nonzero(
                    still_failed, as_tuple=False
                )[:, 0]
                exact_indices = failed_indices.index_select(0, exact_local)
                exact_values, exact_vectors = torch.linalg.eigh(
                    data.index_select(0, exact_indices).contiguous()
                )
                safe_vectors = safe_vectors.clone()
                safe_values = safe_values.clone()
                safe_vectors[exact_local] = exact_vectors
                safe_values[exact_local] = exact_values
                event["exact_rows"] = int(exact_local.numel())
            vectors = vectors.clone()
            values = values.clone()
            vectors[failed_indices] = safe_vectors
            values[failed_indices] = safe_values
        events.append(event)
        return vectors, values

    guarded.events = events
    return guarded


NORMAL_GUARD = make_guarded_dense()


@contextmanager
def patched(function=None):
    if function is not None:
        sub._e083_dense512 = function
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL_DENSE


@torch.no_grad()
def parent(data, guarded):
    with patched(NORMAL_GUARD if guarded else None):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs, label):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"prod={row['production']:.6f} cand={row['candidate']:.6f} "
            f"delta={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_production_minus_guard_ms": savings,
        "median_paired_production_minus_guard_ms": statistics.median(savings),
        "guard_faster_pairs": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


def guard_scan(vectors, values):
    failed = ~finite_rows(vectors, values)
    return bool(failed.any().item())


def guard_only_timing(vectors, values, pairs=24):
    guard_scan(vectors, values)
    torch.cuda.synchronize()
    samples = []
    for _ in range(pairs):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        failed = guard_scan(vectors, values)
        end.record()
        end.synchronize()
        if failed:
            raise RuntimeError("unexpected non-finite normal output")
        samples.append(float(begin.elapsed_time(end)))
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def injection_case(data, *, row, inject_safe):
    production = ORIGINAL_DENSE(data)
    function = make_guarded_dense(
        inject_fast_row=row, inject_safe=inject_safe
    )
    candidate = function(data)
    torch.cuda.synchronize()
    unaffected = torch.arange(data.shape[0], device=data.device) != row
    result = {
        "row": row,
        "inject_safe": inject_safe,
        "event": function.events[-1],
        "all_finite": bool(
            finite_rows(candidate[0], candidate[1]).all().item()
        ),
        "unaffected_vectors_bitwise": bool(
            torch.equal(production[0][unaffected], candidate[0][unaffected])
        ),
        "unaffected_values_bitwise": bool(
            torch.equal(production[1][unaffected], candidate[1][unaffected])
        ),
        "checker": check_implementation(data, candidate),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    env = environment()
    actual = matrix_for()
    production = parent(actual, False)
    NORMAL_GUARD.events.clear()
    candidate = parent(actual, True)
    torch.cuda.synchronize()
    actual_result = {
        "production_checker": check_implementation(actual, production),
        "candidate_checker": check_implementation(actual, candidate),
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "candidate_all_finite": bool(
            finite_rows(candidate[0], candidate[1]).all().item()
        ),
        "guard_events": list(NORMAL_GUARD.events),
    }
    scan_timing = guard_only_timing(production[0], production[1])

    rotations = []
    for seed in ROTATIONS:
        rotated = matrix_for(seed)
        NORMAL_GUARD.events.clear()
        output = parent(rotated, True)
        checker = check_implementation(rotated, output)
        rotations.append(
            {
                "global_seed": seed,
                "checker": checker,
                "all_finite": bool(
                    finite_rows(output[0], output[1]).all().item()
                ),
                "guard_events": list(NORMAL_GUARD.events),
            }
        )
        print(f"rotation={seed} checker={checker}", flush=True)
        del rotated, output
        assert_hash(f"rotation_{seed}")

    NORMAL_GUARD.events.clear()
    parent32 = paired(
        {
            "production": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        },
        32,
        "parent",
    )
    normal_parent_events = list(NORMAL_GUARD.events)

    # One injected fast-row failure proves selective safe rerun/scatter.  A
    # second case corrupts that safe result too, exercising the exact tier.
    safe_injection = injection_case(actual, row=17, inject_safe=False)
    exact_injection = injection_case(actual, row=23, inject_safe=True)

    all_checks = bool(
        actual_result["candidate_checker"][0]
        and actual_result["candidate_all_finite"]
        and all(row["checker"][0] and row["all_finite"] for row in rotations)
    )
    result = {
        "experiment": "B200 dense512 final finite-row guard",
        "submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "environment": env,
        "guard": {
            "normal": "per-row final Q/L torch.isfinite reduction",
            "tier1": (
                "rerun failed input rows through full E083 dense route with "
                "_e083_split320_impl(skip_first_checkpoint=False)"
            ),
            "tier2": "torch.linalg.eigh only for rows still non-finite",
        },
        "actual": actual_result,
        "rotations": rotations,
        "actual_and_four_rotations_ok": all_checks,
        "guard_only_timing": scan_timing,
        "parent32": parent32,
        "parent32_normal_guard_events": normal_parent_events,
        "safe_injection": safe_injection,
        "exact_injection": exact_injection,
        "injection_gate": bool(
            safe_injection["all_finite"]
            and safe_injection["unaffected_vectors_bitwise"]
            and safe_injection["unaffected_values_bitwise"]
            and safe_injection["checker"][0]
            and safe_injection["event"]["safe_rows"] == 1
            and safe_injection["event"]["exact_rows"] == 0
            and exact_injection["all_finite"]
            and exact_injection["unaffected_vectors_bitwise"]
            and exact_injection["unaffected_values_bitwise"]
            and exact_injection["checker"][0]
            and exact_injection["event"]["safe_rows"] == 1
            and exact_injection["event"]["exact_rows"] == 1
        ),
        "decision": "RUNNING",
        "submission_sha256_at_finish": None,
    }
    result["decision"] = (
        "PROMOTE_FINAL_FINITE_GUARD"
        if result["actual_and_four_rotations_ok"]
        and result["injection_gate"]
        else "NO_GO_GUARD_CORRECTNESS"
    )
    assert_hash("finish")
    result["submission_sha256_at_finish"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "actual_and_four_rotations_ok": all_checks,
                "guard_only_timing": scan_timing,
                "parent32": parent32,
                "safe_injection": safe_injection,
                "exact_injection": exact_injection,
                "injection_gate": result["injection_gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
