"""Short integrated confirmation of E690's dense2048 atomic Newton removal."""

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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
ORIGINAL_LEAF = sub._e503_large_dense_recursive512_leaf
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


def compile_pre_e690_baseline():
    source = inspect.getsource(ORIGINAL_LEAF).replace(
        "def _e503_large_dense_recursive512_leaf(",
        "def e691_pre_e690_recursive512_leaf(",
        1,
    )
    child_old = """    child_values, child_vectors = _e208_dense1024_leaf_eigh(
        children, final_newton=False
    )
"""
    child_new = """    child_values, child_vectors = _e208_dense1024_leaf_eigh(children)
"""
    if source.count(child_old) != 1:
        raise RuntimeError("integrated E208 call changed")
    insertion = """    values, order = values.sort(dim=-1)
"""
    newton = """    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)

    values, order = values.sort(dim=-1)
"""
    if source.count(insertion) != 1:
        raise RuntimeError("E503 sort insertion point changed")
    namespace = dict(sub.__dict__)
    exec(
        source.replace(child_old, child_new, 1).replace(insertion, newton, 1),
        namespace,
    )
    return namespace["e691_pre_e690_recursive512_leaf"]


BASELINE_LEAF = compile_pre_e690_baseline()


@contextmanager
def patched_baseline(enabled: bool):
    sub._e503_large_dense_recursive512_leaf = (
        BASELINE_LEAF if enabled else ORIGINAL_LEAF
    )
    try:
        yield
    finally:
        sub._e503_large_dense_recursive512_leaf = ORIGINAL_LEAF


def matrix() -> torch.Tensor:
    return generate_input(
        8,
        2048,
        1,
        benchmark_input_seed(224466),
        "dense",
    )


def solver_kwargs(leaf_solver) -> dict:
    def orthogonalize_large(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return {
        "sign_iterations": 3,
        "range_iterations": 8,
        "reorthogonalize_every": 4,
        "lanczos_steps": 3,
        "split_levels": 2,
        "child_sign_iterations": 5,
        "child_range_iterations": 8,
        "child_lanczos_steps": 3,
        "child_boundary_width": 0,
        "boundary_width": 0,
        "newton_steps": 1,
        "rayleigh_values": True,
        "low_precision_sign": True,
        "asymmetric_high_iterations": 1,
        "asymmetric_direct_complement": False,
        "asymmetric_normalize_high": False,
        "orthogonalize_fn": orthogonalize_large,
        "leaf_solver": leaf_solver,
    }


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def raw_audit(data: torch.Tensor, baseline: bool) -> dict:
    leaf = BASELINE_LEAF if baseline else ORIGINAL_LEAF
    output = sub.spectral_split_eigh_2048(data, **solver_kwargs(leaf))
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


def row_keys(data: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (data[:, 0, 0], data[:, 1, 1], data[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def guarded_audit(data: torch.Tensor, baseline: bool) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    exact_keys: list[tuple[float, float, float]] = []
    calls = 0

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        nonlocal calls
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            calls += 1
            exact_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched_baseline(baseline):
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    if any(key not in index_by_key for key in exact_keys):
        raise RuntimeError("unmapped fallback row")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "full_n2048_eigh_calls": calls,
        "fallback_indices": sorted({index_by_key[key] for key in exact_keys}),
    }
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, baseline: bool):
    with patched_baseline(baseline):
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


def paired(data: torch.Tensor) -> dict:
    baseline = lambda: parent(data, True)
    integrated = lambda: parent(data, False)
    for function in (baseline, integrated, integrated, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"pre_e690_baseline": [], "integrated": []}
    savings = []
    for pair in range(12):
        functions = (
            (("pre_e690_baseline", baseline), ("integrated", integrated))
            if pair % 2 == 0
            else (("integrated", integrated), ("pre_e690_baseline", baseline))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["pre_e690_baseline"] - local["integrated"])
    return {
        "pairs": 12,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "integrated_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E690 integrated dense2048 confirmation",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
    }
    data = matrix()
    result["pre_e690_baseline"] = {
        "raw": raw_audit(data, True),
        "guarded": guarded_audit(data, True),
    }
    result["integrated"] = {
        "raw": raw_audit(data, False),
        "guarded": guarded_audit(data, False),
    }
    result["fallback_mask_equal"] = bool(
        result["pre_e690_baseline"]["guarded"]["fallback_indices"]
        == result["integrated"]["guarded"]["fallback_indices"]
        and result["pre_e690_baseline"]["guarded"]["full_n2048_eigh_calls"]
        == result["integrated"]["guarded"]["full_n2048_eigh_calls"]
    )
    result["parent12"] = paired(data)
    result["confirmed"] = bool(
        result["integrated"]["raw"]["checker"][0]
        and result["integrated"]["raw"]["finite"]
        and result["integrated"]["guarded"]["checker"][0]
        and result["integrated"]["guarded"]["finite"]
        and result["fallback_mask_equal"]
        and result["parent12"]["median_paired_saving_ms"] >= 0.3
        and result["parent12"]["integrated_wins"] >= 9
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e691_dense2048_integrated_0517c9ba.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "confirmed": result["confirmed"],
        "integrated_raw_strict": result["integrated"]["raw"]["checker"][0],
        "integrated_guarded_strict": result["integrated"]["guarded"]["checker"][0],
        "fallback_mask_equal": result["fallback_mask_equal"],
        "paired_saving_ms": result["parent12"]["median_paired_saving_ms"],
        "wins": result["parent12"]["integrated_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
