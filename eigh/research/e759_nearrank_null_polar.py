"""Ablate nearrank1024's two null polar steps before complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_ROTATIONS = (
    1, 3, 7, 31, 42, 127, 257, 1021,
    7919, 65536, 104729, 271828, 314159, 999983,
    20260704, 42424242,
)
OUTPUT = ROOT / "results/e759_nearrank_null_polar.json"
ORIGINAL_CANDIDATE = sub.nearrank1024_qr_candidate
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_POSITIVE = sub.nearrank_positive768_candidate
ORIGINAL_DENSE_SPECIALIST = sub._dense_1024_specialized


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_variant(steps: int):
    name = f"e759_nearrank1024_null_polar{steps}"
    source = inspect.getsource(ORIGINAL_CANDIDATE).replace(
        "def nearrank1024_qr_candidate(", f"def {name}(", 1
    )
    block = """    for _ in range(2):
        gram = null.mT @ null
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        null = null @ gram
"""
    if source.count(block) != 1:
        raise RuntimeError("nearrank null polar anchor changed")
    replacement = "" if steps == 0 else block.replace("range(2)", "range(1)")
    source = source.replace(block, replacement, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name], source


POLAR1, POLAR1_SOURCE = build_variant(1)
POLAR0, POLAR0_SOURCE = build_variant(0)
FUNCTIONS = {
    "production_polar2": ORIGINAL_CANDIDATE,
    "polar1": POLAR1,
    "polar0": POLAR0,
}
CANDIDATES = ("polar1", "polar0")


@contextmanager
def patched(label: str):
    sub.nearrank1024_qr_candidate = FUNCTIONS[label]
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL_CANDIDATE


def matrix_for(case: str, rotation: int | None = None) -> torch.Tensor:
    if case == "nearrank1024":
        declared, condition, structure = 770005, 0, "nearrank"
    elif case == "pure_dense1024":
        declared, condition, structure = 75342, 2, "dense"
    else:
        raise ValueError(case)
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(
        60,
        1024,
        condition,
        benchmark_input_seed(declared),
        structure,
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def finite(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def audited_parent(data: torch.Tensor, label: str) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {
        "in_certificate": False,
        "certificate_calls": 0,
        "candidate_calls": 0,
    }
    selected = FUNCTIONS[label]

    def candidate_wrapper(*args, **kwargs):
        state["candidate_calls"] += 1
        return selected(*args, **kwargs)

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    sub.nearrank1024_qr_candidate = candidate_wrapper
    torch.linalg.eigh = eigh_wrapper
    sub._certify_eigh_output = certificate_wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE
        torch.linalg.eigh = ORIGINAL_EIGH
        sub.nearrank1024_qr_candidate = ORIGINAL_CANDIDATE
    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact rows: {unknown[:2]}")
    checker = check_implementation(data, output)
    finite_value = finite(output)
    result = {
        "checker": checker,
        "finite": finite_value,
        "passed": bool(checker[0] and finite_value),
        "certificate_calls": state["certificate_calls"],
        "candidate_calls": state["candidate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
    }
    del output
    return result


def masks_equal(production: dict, candidate: dict) -> bool:
    return bool(
        production["certificate_calls"] == candidate["certificate_calls"]
        and production["certificate_repair_indices"]
        == candidate["certificate_repair_indices"]
        and production["outside_certificate_exact_indices"]
        == candidate["outside_certificate_exact_indices"]
    )


def screen_row(data: torch.Tensor, label: str, production: dict) -> dict:
    candidate = audited_parent(data, label)
    equal = masks_equal(production, candidate)
    return {
        "candidate_label": label,
        "production": production,
        "candidate": candidate,
        "certificate_and_outside_exact_masks_equal": equal,
        "safe": bool(
            production["passed"]
            and candidate["passed"]
            and equal
            and production["candidate_calls"] == 1
            and candidate["candidate_calls"] == 1
        ),
    }


@torch.no_grad()
def parent(data: torch.Tensor, label: str):
    with patched(label):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired_many(data: torch.Tensor, labels: list[str], pairs: int = 32) -> dict:
    functions = {
        label: (lambda label=label: parent(data, label))
        for label in ("production_polar2", *labels)
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {label: [] for label in functions}
    savings = {label: [] for label in labels}
    for pair_index in range(pairs):
        order = tuple(functions)
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for label in order:
            local[label] = elapsed(functions[label])
            samples[label].append(local[label])
        for label in labels:
            savings[label].append(
                local["production_polar2"] - local[label]
            )
        watchdog(f"parent32_{pair_index + 1}")
    return {
        "pairs": pairs,
        "median_ms": {
            label: statistics.median(values)
            for label, values in samples.items()
        },
        "median_paired_saving_ms": {
            label: statistics.median(values)
            for label, values in savings.items()
        },
        "candidate_wins": {
            label: sum(value > 0.0 for value in values)
            for label, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    production_source = inspect.getsource(ORIGINAL_CANDIDATE)
    result = {
        "experiment": "E759 nearrank1024 pre-complete-QR null polar ownership",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "submission_modified": False,
        "standard_rotations": list(STANDARD_ROTATIONS),
        "extra_rotations": list(EXTRA_ROTATIONS),
        "static_scope": {
            "production_has_two_null_polars": (
                "for _ in range(2):\n        gram = null.mT @ null"
                in production_source
            ),
            "polar1_has_one_null_polar": (
                "for _ in range(1):\n        gram = null.mT @ null"
                in POLAR1_SOURCE
            ),
            "polar0_removes_null_polar": (
                "gram = null.mT @ null" not in POLAR0_SOURCE
            ),
            "projector_application_retained": bool(
                "null = projector @ null" in POLAR1_SOURCE
                and "null = projector @ null" in POLAR0_SOURCE
            ),
            "complete_qr_retained": bool(
                "complete=True, newton_steps=0" in POLAR1_SOURCE
                and "complete=True, newton_steps=0" in POLAR0_SOURCE
            ),
            "positive768_identity_unchanged": (
                sub.nearrank_positive768_candidate is ORIGINAL_POSITIVE
            ),
            "pure_dense_specialist_identity_unchanged": (
                sub._dense_1024_specialized is ORIGINAL_DENSE_SPECIALIST
            ),
        },
        "pure_dense_isolation": None,
        "base_screen": {label: [] for label in CANDIDATES},
        "base_passing": [],
        "extra_screen": {},
        "wide_passing": [],
        "parent32": None,
        "decision": "RUNNING",
    }
    if not all(result["static_scope"].values()):
        result["decision"] = "NO_GO_STATIC_SCOPE"
        write(result)
        return

    pure = matrix_for("pure_dense1024")
    pure_audit = audited_parent(pure, "polar1")
    result["pure_dense_isolation"] = {
        "checker": pure_audit["checker"],
        "finite": pure_audit["finite"],
        "candidate_calls": pure_audit["candidate_calls"],
        "isolated": bool(
            pure_audit["passed"] and pure_audit["candidate_calls"] == 0
        ),
    }
    del pure

    actual = matrix_for("nearrank1024")
    base_safe = {label: True for label in CANDIDATES}
    for rotation in (None, *STANDARD_ROTATIONS):
        data = actual if rotation is None else matrix_for(
            "nearrank1024", rotation
        )
        production = audited_parent(data, "production_polar2")
        seed_label = "actual" if rotation is None else f"rotation_{rotation}"
        for label in CANDIDATES:
            row = screen_row(data, label, production)
            row.update({"seed_label": seed_label, "rotation": rotation})
            result["base_screen"][label].append(row)
            base_safe[label] = base_safe[label] and row["safe"]
            print(
                f"base {label} {seed_label} "
                f"strict={row['candidate']['passed']} "
                f"masks_equal={row['certificate_and_outside_exact_masks_equal']} "
                f"cert={row['candidate']['certificate_repair_indices']} "
                f"outside={row['candidate']['outside_certificate_exact_indices']}",
                flush=True,
            )
            watchdog(f"base_{label}_{seed_label}")
        if rotation is not None:
            del data
        write(result)
    base_passing = [label for label in CANDIDATES if base_safe[label]]
    result["base_passing"] = base_passing
    if not base_passing:
        result["decision"] = "NO_GO_BASE_SCREEN"
        result["submission_sha256_at_finish"] = source_hash()
        write(result)
        return

    wide_safe = {label: True for label in base_passing}
    result["extra_screen"] = {label: [] for label in base_passing}
    for rotation in EXTRA_ROTATIONS:
        data = matrix_for("nearrank1024", rotation)
        production = audited_parent(data, "production_polar2")
        for label in base_passing:
            row = screen_row(data, label, production)
            row.update({
                "seed_label": f"rotation_{rotation}",
                "rotation": rotation,
            })
            result["extra_screen"][label].append(row)
            wide_safe[label] = wide_safe[label] and row["safe"]
            print(
                f"extra {label} rotation_{rotation} "
                f"strict={row['candidate']['passed']} "
                f"masks_equal={row['certificate_and_outside_exact_masks_equal']} "
                f"cert={row['candidate']['certificate_repair_indices']} "
                f"outside={row['candidate']['outside_certificate_exact_indices']}",
                flush=True,
            )
            watchdog(f"extra_{label}_{rotation}")
        del data
        write(result)
    wide_passing = [label for label in base_passing if wide_safe[label]]
    result["wide_passing"] = wide_passing
    if not wide_passing:
        result["decision"] = "NO_GO_WIDE_SCREEN"
        result["submission_sha256_at_finish"] = source_hash()
        write(result)
        return

    result["parent32"] = paired_many(actual, wide_passing, 32)
    result["candidate_gates"] = {
        label: {
            "base_actual_plus_4_safe": base_safe[label],
            "extra_16_safe": wide_safe[label],
            "median_saving_at_least_0_5_ms": (
                result["parent32"]["median_paired_saving_ms"][label]
                >= 0.5
            ),
            "candidate_wins_at_least_20_of_32": (
                result["parent32"]["candidate_wins"][label] >= 20
            ),
        }
        for label in wide_passing
    }
    promoted = [
        label
        for label, gates in result["candidate_gates"].items()
        if all(gates.values())
    ]
    result["promoted"] = promoted
    result["selected"] = (
        max(
            promoted,
            key=lambda label: result["parent32"][
                "median_paired_saving_ms"
            ][label],
        )
        if promoted
        else None
    )
    result["decision"] = "GO" if promoted else "NO_GO_PERFORMANCE"
    watchdog("finish")
    result["submission_sha256_at_finish"] = source_hash()
    write(result)
    print(json.dumps({
        "decision": result["decision"],
        "base_passing": base_passing,
        "wide_passing": wide_passing,
        "promoted": promoted,
        "selected": result["selected"],
        "parent_savings_ms": result["parent32"][
            "median_paired_saving_ms"
        ],
        "parent_wins": result["parent32"]["candidate_wins"],
        "pure_dense_isolation": result["pure_dense_isolation"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
