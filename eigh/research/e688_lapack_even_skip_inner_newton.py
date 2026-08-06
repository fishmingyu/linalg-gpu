"""Research-only audit of removing LAPACK-even's inner full-Q Newton step."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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


EXPECTED_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 780001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def make_candidate():
    source = inspect.getsource(ORIGINAL_MANUAL)
    source = source.replace(
        "def lapack_even_manual(",
        "def e688_lapack_even_manual_skip_inner_newton(",
        1,
    )
    old = """    gram512 = q.mT @ q
    gram512.mul_(-0.5)
    gram512.diagonal(dim1=-2, dim2=-1).add_(1.5)
    q = q @ gram512

"""
    if source.count(old) != 1:
        raise RuntimeError("inner full-Q Newton block changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, "", 1), namespace)
    return namespace["e688_lapack_even_manual_skip_inner_newton"]


CANDIDATE_MANUAL = make_candidate()


@contextmanager
def patched_manual(candidate: bool):
    if candidate:
        sub.lapack_even_manual = CANDIDATE_MANUAL
    try:
        yield
    finally:
        sub.lapack_even_manual = ORIGINAL_MANUAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def audited_parent(data: torch.Tensor, candidate: bool) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    hard_keys: list[tuple[float, float, float]] = []
    certificate_keys: list[tuple[float, float, float]] = []

    def safe_wrapper(matrix: torch.Tensor):
        hard_keys.extend(row_keys(matrix))
        return ORIGINAL_SAFE(matrix)

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            certificate_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched_manual(candidate):
        sub._lapack_even_safe_solver = safe_wrapper
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
            sub._lapack_even_safe_solver = ORIGINAL_SAFE

    unknown = [
        key
        for key in (*hard_keys, *certificate_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped fallback rows: {unknown[:2]}")
    vectors, values = output
    finite = bool(
        torch.isfinite(vectors).all().item()
        and torch.isfinite(values).all().item()
    )
    checker = check_implementation(data, output)
    return {
        "checker": checker,
        "finite": finite,
        "hard_fallback_indices": sorted(
            {index_by_key[key] for key in hard_keys}
        ),
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
    }


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched_manual(candidate):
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


def paired(functions: dict[str, object], pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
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
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def full_q_newton(vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "LAPACK-even512 remove inner full-Q Newton",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "cases": [],
    }
    actual = matrix_for()

    with patched_manual(True):
        stage_vectors, _, _ = sub._lapack_even_fast_solver(
            actual,
            child_low_precision_sign=False,
            return_risk=True,
        )
    result["inner_newton_stage24"] = paired(
        {
            "production": lambda: full_q_newton(stage_vectors),
            "candidate": lambda: stage_vectors,
        },
        24,
    )
    del stage_vectors

    all_correct = True
    all_finite = True
    masks_equal = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = audited_parent(data, False)
        candidate = audited_parent(data, True)
        hard_equal = (
            production["hard_fallback_indices"]
            == candidate["hard_fallback_indices"]
        )
        certificate_equal = (
            production["certificate_repair_indices"]
            == candidate["certificate_repair_indices"]
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidate": candidate,
            "hard_fallback_mask_equal": hard_equal,
            "certificate_mask_equal": certificate_equal,
        }
        result["cases"].append(row)
        all_correct = all_correct and bool(candidate["checker"][0])
        all_finite = all_finite and candidate["finite"]
        masks_equal = masks_equal and hard_equal and certificate_equal
        print(
            f"{row['label']} strict={candidate['checker'][0]} "
            f"finite={candidate['finite']} hard_equal={hard_equal} "
            f"certificate_equal={certificate_equal} "
            f"hard={candidate['hard_fallback_indices']} "
            f"certificate={candidate['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["parent32"] = paired(
        {
            "production": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        },
        32,
    )
    parent_timing = result["parent32"]
    result["gates"] = {
        "strict_actual_plus_4": all_correct,
        "finite_actual_plus_4": all_finite,
        "fallback_and_certificate_masks_equal": masks_equal,
        "parent_saving_at_least_0_5_ms": (
            parent_timing["median_paired_saving_ms"] >= 0.5
        ),
        "parent_candidate_wins_at_least_24_of_32": (
            parent_timing["candidate_wins"] >= 24
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e688_lapack_even_skip_inner_newton.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "stage_saving_ms": result["inner_newton_stage24"][
                    "median_paired_saving_ms"
                ],
                "parent_saving_ms": parent_timing[
                    "median_paired_saving_ms"
                ],
                "parent_wins": parent_timing["candidate_wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
