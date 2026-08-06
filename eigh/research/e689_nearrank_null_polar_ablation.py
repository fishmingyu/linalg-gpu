"""Research-only audit of nearrank1024's two pre-complete-QR polar steps."""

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


EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CANDIDATE = sub.nearrank1024_qr_candidate
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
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


def make_variant(steps: int):
    source = inspect.getsource(ORIGINAL_CANDIDATE)
    name = f"e689_nearrank1024_null_polar{steps}"
    source = source.replace(
        "def nearrank1024_qr_candidate(", f"def {name}(", 1
    )
    old = """    for _ in range(2):
        gram = null.mT @ null
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        null = null @ gram
"""
    if source.count(old) != 1:
        raise RuntimeError("pre-complete-QR polar block changed")
    if steps == 0:
        replacement = ""
    else:
        replacement = old.replace("range(2)", f"range({steps})")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, replacement, 1), namespace)
    return namespace[name]


VARIANTS = {0: make_variant(0), 1: make_variant(1)}


@contextmanager
def patched(steps: int):
    sub.nearrank1024_qr_candidate = (
        ORIGINAL_CANDIDATE if steps == 2 else VARIANTS[steps]
    )
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL_CANDIDATE


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared),
        "nearrank",
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def raw_audit(data: torch.Tensor, steps: int) -> dict:
    with patched(steps):
        output = sub._nearrank1024_eigh(
            data,
            low_precision_projector=False,
            low_precision_sign=True,
        )
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


@torch.no_grad()
def guarded_audit(data: torch.Tensor, steps: int) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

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

    with patched(steps):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH

    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact-repair rows: {unknown[:2]}")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
    }
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, steps: int):
    with patched(steps):
        return sub.custom_kernel(data)


@torch.no_grad()
def make_polar_input(matrix: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = matrix.shape
        nullity, positive_rank = n // 4, 3 * n // 4
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
        ratio = 10.0 ** (1.0 / (positive_rank - 1))
        trace_constant = 0.1 * (ratio**positive_rank - 1.0) / (ratio - 1.0)
        upper = (
            matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            / trace_constant
        )
        projector = eye - matrix / upper[:, None, None]
        for _ in range(6):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)
        null = sub.cholesky_orthonormalize(
            projector[:, :, :nullity].clone(), passes=1, ridge=1.0e-6
        )
        return projector @ null
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def polar_steps(null: torch.Tensor, steps: int):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        result = null
        for _ in range(steps):
            gram = result.mT @ result
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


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


def paired(production, candidate, pairs: int) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        functions = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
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
def gram_error(vectors: torch.Tensor) -> dict:
    gram = vectors.mT @ vectors
    identity = torch.eye(
        vectors.shape[-1], device=vectors.device, dtype=vectors.dtype
    )
    error = gram - identity
    return {
        "max_abs": float(error.abs().amax().item()),
        "max_row_sum": float(error.abs().sum(dim=1).amax().item()),
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "nearrank1024 pre-complete-QR null polar ablation",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "cases": [],
        "stage24": {},
    }
    actual = matrix_for()
    null = make_polar_input(actual)
    result["stage_input_gram_error"] = gram_error(null)
    for steps in (0, 1):
        result["stage24"][f"polar_{steps}"] = paired(
            lambda: polar_steps(null, 2),
            lambda steps=steps: polar_steps(null, steps),
            24,
        )
        candidate_null = polar_steps(null, steps)
        result["stage24"][f"polar_{steps}"]["candidate_gram_error"] = (
            gram_error(candidate_null)
        )
        del candidate_null
    production_null = polar_steps(null, 2)
    result["production_polar2_gram_error"] = gram_error(production_null)
    del production_null, null

    safe = {0: True, 1: True}
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = {
            "raw": raw_audit(data, 2),
            "guarded": guarded_audit(data, 2),
        }
        candidates = {}
        for steps in (0, 1):
            candidate = {
                "raw": raw_audit(data, steps),
                "guarded": guarded_audit(data, steps),
            }
            mask_equal = (
                candidate["guarded"]["certificate_repair_indices"]
                == production["guarded"]["certificate_repair_indices"]
            )
            outside_equal = (
                candidate["guarded"]["outside_certificate_exact_indices"]
                == production["guarded"]["outside_certificate_exact_indices"]
            )
            certificate_calls_equal = (
                candidate["guarded"]["certificate_calls"]
                == production["guarded"]["certificate_calls"]
            )
            candidate["certificate_repair_mask_equal"] = mask_equal
            candidate["outside_exact_mask_equal"] = outside_equal
            candidate["certificate_calls_equal"] = certificate_calls_equal
            local_safe = bool(
                candidate["raw"]["checker"][0]
                and candidate["raw"]["finite"]
                and candidate["guarded"]["checker"][0]
                and candidate["guarded"]["finite"]
                and mask_equal
                and outside_equal
                and certificate_calls_equal
            )
            candidate["safe"] = local_safe
            safe[steps] = safe[steps] and local_safe
            candidates[f"polar_{steps}"] = candidate
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidates": candidates,
        }
        result["cases"].append(row)
        print(
            f"{row['label']} "
            f"p0={candidates['polar_0']['safe']} "
            f"p1={candidates['polar_1']['safe']} "
            f"prod_repair={production['guarded']['certificate_repair_indices']} "
            f"p0_repair={candidates['polar_0']['guarded']['certificate_repair_indices']} "
            f"p1_repair={candidates['polar_1']['guarded']['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    selected = 0 if safe[0] else (1 if safe[1] else None)
    result["safe_actual_plus_4"] = {f"polar_{steps}": safe[steps] for steps in (0, 1)}
    result["selected_polar_steps"] = selected
    result["parent32"] = {}
    for steps in (0, 1):
        result["parent32"][f"polar_{steps}"] = paired(
            lambda: parent(actual, 2),
            lambda steps=steps: parent(actual, steps),
            32,
        )
    parent_timing = (
        None if selected is None else result["parent32"][f"polar_{selected}"]
    )
    result["gates"] = {
        "safe_selected_actual_plus_4": selected is not None,
        "parent_saving_at_least_0_3_ms": bool(
            parent_timing is not None
            and parent_timing["median_paired_saving_ms"] >= 0.3
        ),
        "parent_candidate_wins_at_least_24_of_32": bool(
            parent_timing is not None
            and parent_timing["candidate_wins"] >= 24
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e689_nearrank_null_polar_ablation.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_polar_steps": selected,
                "stage0_saving_ms": result["stage24"]["polar_0"][
                    "median_paired_saving_ms"
                ],
                "stage1_saving_ms": result["stage24"]["polar_1"][
                    "median_paired_saving_ms"
                ],
                "parent_saving_ms": (
                    None
                    if parent_timing is None
                    else parent_timing["median_paired_saving_ms"]
                ),
                "parent_wins": (
                    None if parent_timing is None else parent_timing["candidate_wins"]
                ),
                "parent0_saving_ms": result["parent32"]["polar_0"][
                    "median_paired_saving_ms"
                ],
                "parent0_wins": result["parent32"]["polar_0"][
                    "candidate_wins"
                ],
                "parent1_saving_ms": result["parent32"]["polar_1"][
                    "median_paired_saving_ms"
                ],
                "parent1_wins": result["parent32"]["polar_1"][
                    "candidate_wins"
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
