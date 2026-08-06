"""Current-hash audit of nearrank positive768's final rank384 CQR.

The null-space second CQR and dense1024 root/child checkpoint families are
already closed by prior art.  This research-only experiment preserves the two
earlier rank384 range checkpoints and replaces only zero-based rank384 call 2
(the projected-high final CQR) with one or two IEEE FP32 Newton-polar steps.
It never edits submission.py.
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
TARGET_CALL = 2
ORIGINAL = sub._nearrank_recursive_orthogonalize


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared),
        "nearrank",
    )


@torch.no_grad()
def polar(matrix: torch.Tensor, steps: int) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        result = matrix
        for _ in range(steps):
            gram = result.mT @ result
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(steps: int | None, capture: list | None = None):
    rank384_calls = {"count": 0}
    coverage = []

    def wrapper(matrix: torch.Tensor, **kwargs):
        if matrix.shape[-1] != 384:
            return ORIGINAL(matrix, **kwargs)
        index = rank384_calls["count"]
        rank384_calls["count"] += 1
        targeted = index == TARGET_CALL
        coverage.append(
            {
                "zero_based_call": index,
                "shape": list(matrix.shape),
                "targeted": targeted,
                "replacement": None if steps is None else f"polar{steps}",
            }
        )
        if capture is not None:
            capture.append(
                {
                    "zero_based_call": index,
                    "matrix": matrix.detach().clone(),
                    "kwargs": dict(kwargs),
                }
            )
        if targeted and steps is not None:
            return polar(matrix, steps)
        return ORIGINAL(matrix, **kwargs)

    sub._nearrank_recursive_orthogonalize = wrapper
    try:
        yield coverage
    finally:
        sub._nearrank_recursive_orthogonalize = ORIGINAL


@torch.no_grad()
def raw_parent(data: torch.Tensor, steps: int | None = None):
    with patched(steps) as coverage:
        output = sub._nearrank1024_eigh(
            data,
            low_precision_projector=True,
            low_precision_sign=True,
        )
    return output, coverage


@torch.no_grad()
def guarded_parent(data: torch.Tensor, steps: int | None = None):
    with patched(steps) as coverage:
        output = sub.custom_kernel(data)
    return output, coverage


@torch.no_grad()
def counted_guarded(data: torch.Tensor, steps: int | None) -> dict:
    original_eigh = torch.linalg.eigh
    fallback = {"full_n1024_calls": 0, "full_n1024_rows": 0}

    def counted(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            fallback["full_n1024_calls"] += 1
            fallback["full_n1024_rows"] += int(matrix.shape[0])
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        output, coverage = guarded_parent(data, steps)
    finally:
        torch.linalg.eigh = original_eigh
    checker = check_implementation(data, output)
    del output
    return {"checker": checker, "fallback": fallback, "coverage": coverage}


def gram_health(matrix: torch.Tensor) -> dict:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = matrix.mT @ matrix
    finally:
        torch.set_float32_matmul_precision(previous)
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    return {
        "finite": bool(torch.isfinite(gram).all().item()),
        "diagonal_min_before_identity_shift": float((diagonal + 1.0).amin().item()),
        "diagonal_max_before_identity_shift": float((diagonal + 1.0).amax().item()),
        "identity_residual_amax": float(gram.abs().amax().item()),
        "identity_residual_l1_max": float(gram.abs().sum(dim=-1).amax().item()),
    }


def elapsed(function) -> float:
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


def paired(functions: dict, pairs: int) -> dict:
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "nearrank positive768 final rank384 CQR polar audit",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "prior_art": {
            "dense1024_root": "BW429 closed final root normalize/Newton via exact fallback slowdown",
            "dense1024_child": "BW471 closed final child Newton1/2/3 via all-row exact repair",
            "nearrank_null": "E562 two-polar replacement already integrated",
            "novel_target": "positive768 zero-based rank384 call2 projected-high final CQR",
        },
    }
    actual = matrix_for()

    # Audit the three current rank384 phases and retain the exact final input.
    capture = []
    with patched(None, capture) as phase_coverage:
        production_raw = sub._nearrank1024_eigh(
            actual,
            low_precision_projector=True,
            low_precision_sign=True,
        )
    production_raw_checker = check_implementation(actual, production_raw)
    del production_raw
    if len(capture) != 3 or {row["zero_based_call"] for row in capture} != {0, 1, 2}:
        raise RuntimeError(f"unexpected rank384 schedule: {phase_coverage}")
    phases = []
    for row in capture:
        phases.append(
            {
                "zero_based_call": row["zero_based_call"],
                "shape": list(row["matrix"].shape),
                "input_gram_health": gram_health(row["matrix"]),
                "kwargs": row["kwargs"],
            }
        )
    target = next(row for row in capture if row["zero_based_call"] == TARGET_CALL)
    raw = target["matrix"]
    kwargs = target["kwargs"]
    result["phase_audit"] = {
        "coverage": phase_coverage,
        "production_raw_checker": production_raw_checker,
        "phases": phases,
    }

    production_guard = counted_guarded(actual, None)
    variants = {}
    survivors = []
    for steps in (1, 2):
        name = f"polar{steps}"
        raw_output, raw_coverage = raw_parent(actual, steps)
        raw_checker = check_implementation(actual, raw_output)
        del raw_output
        guarded = counted_guarded(actual, steps)
        stage = paired(
            {
                "production": lambda: ORIGINAL(raw, **kwargs),
                "candidate": lambda steps=steps: polar(raw, steps),
            },
            24,
        )
        production_basis = ORIGINAL(raw, **kwargs)
        candidate_basis = polar(raw, steps)
        stage["production_output_gram_health"] = gram_health(production_basis)
        stage["candidate_output_gram_health"] = gram_health(candidate_basis)
        del production_basis, candidate_basis
        row = {
            "actual_raw_checker": raw_checker,
            "actual_raw_coverage": raw_coverage,
            "actual_guarded": guarded,
            "stage24": stage,
            "rotations": [],
            "parent32": None,
            "gate": False,
        }
        variants[name] = row
        actual_ok = bool(
            raw_checker[0]
            and guarded["checker"][0]
            and len(raw_coverage) == 3
            and sum(item["targeted"] for item in raw_coverage) == 1
            and guarded["fallback"] == production_guard["fallback"]
            and stage["wins"] >= 18
        )
        print(
            f"{name} actual_raw={raw_checker[0]} guard={guarded['checker'][0]} "
            f"fallback={guarded['fallback']} stage_save="
            f"{stage['median_paired_saving_ms']:.6f}ms "
            f"wins={stage['wins']}/24",
            flush=True,
        )
        if actual_ok:
            survivors.append(steps)

    # Strict raw + guarded checks, with fallback parity, on four rotations.
    production_rotation_guards = {}
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        production_rotation_guards[rotation] = counted_guarded(data, None)
        for steps in tuple(survivors):
            name = f"polar{steps}"
            raw_output, coverage = raw_parent(data, steps)
            raw_checker = check_implementation(data, raw_output)
            del raw_output
            guarded = counted_guarded(data, steps)
            variants[name]["rotations"].append(
                {
                    "global_seed": rotation,
                    "raw_checker": raw_checker,
                    "coverage": coverage,
                    "guarded": guarded,
                    "production_fallback": production_rotation_guards[rotation]["fallback"],
                }
            )
            print(
                f"{name} rotation={rotation} raw={raw_checker[0]} "
                f"guard={guarded['checker'][0]} fallback={guarded['fallback']}",
                flush=True,
            )
        del data

    for steps in survivors:
        name = f"polar{steps}"
        row = variants[name]
        rotations_ok = bool(
            len(row["rotations"]) == len(ROTATIONS)
            and all(item["raw_checker"][0] for item in row["rotations"])
            and all(item["guarded"]["checker"][0] for item in row["rotations"])
            and all(
                item["guarded"]["fallback"] == item["production_fallback"]
                for item in row["rotations"]
            )
        )
        if not rotations_ok:
            continue
        row["parent32"] = paired(
            {
                "production": lambda: guarded_parent(actual, None)[0],
                "candidate": lambda steps=steps: guarded_parent(actual, steps)[0],
            },
            32,
        )
        row["gate"] = bool(
            row["parent32"]["median_paired_saving_ms"] >= 0.5
            and row["parent32"]["wins"] >= 24
        )
        print(
            f"{name} parent_save={row['parent32']['median_paired_saving_ms']:.6f}ms "
            f"wins={row['parent32']['wins']}/32 gate={row['gate']}",
            flush=True,
        )

    result["actual_production_guarded"] = production_guard
    result["production_rotation_guards"] = production_rotation_guards
    result["variants"] = variants
    promoted = [name for name, row in variants.items() if row["gate"]]
    result["promoted"] = promoted
    result["decision"] = "GO" if promoted else "CLOSE_NO_PARENT32_WIN"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e667_nearrank_rank384_final_cqr_polar.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "promoted": promoted}, indent=2))


if __name__ == "__main__":
    main()
