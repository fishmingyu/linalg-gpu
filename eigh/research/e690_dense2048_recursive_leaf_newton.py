"""Research-only dense2048 audit of recursive n512 leaf Newton removal."""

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
DECLARED_SEED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub._e503_large_dense_recursive512_leaf
ORIGINAL_E208 = sub._e208_dense1024_leaf_eigh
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


def e208_no_newton(leaves: torch.Tensor):
    return ORIGINAL_E208(leaves, final_newton=False)


def compile_leaf(name: str, e208_function=ORIGINAL_E208):
    source = inspect.getsource(ORIGINAL_LEAF)
    source = source.replace(
        "def _e503_large_dense_recursive512_leaf(", f"def {name}(", 1
    )
    old = """    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)

"""
    if source.count(old) != 1:
        raise RuntimeError("recursive n512 leaf Newton block changed")
    namespace = dict(sub.__dict__)
    namespace["_e208_dense1024_leaf_eigh"] = e208_function
    exec(source.replace(old, "", 1), namespace)
    return namespace[name]


PRIMARY_LEAF = compile_leaf("e690_recursive512_skip_own_newton")
COMBO_LEAF = compile_leaf(
    "e690_recursive512_skip_own_and_e208_newton", e208_no_newton
)
LEAVES = {
    "production": ORIGINAL_LEAF,
    "skip_e503_newton": PRIMARY_LEAF,
    "skip_e503_and_e208_newton": COMBO_LEAF,
}


@contextmanager
def patched_leaf(mode: str):
    sub._e503_large_dense_recursive512_leaf = LEAVES[mode]
    try:
        yield
    finally:
        sub._e503_large_dense_recursive512_leaf = ORIGINAL_LEAF


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        8,
        2048,
        1,
        benchmark_input_seed(declared),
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
def raw_audit(data: torch.Tensor, mode: str) -> dict:
    output = sub.spectral_split_eigh_2048(
        data, **solver_kwargs(LEAVES[mode])
    )
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def guarded_audit(data: torch.Tensor, mode: str) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    exact_keys: list[tuple[float, float, float]] = []
    full_calls = 0

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        nonlocal full_calls
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            full_calls += 1
            exact_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched_leaf(mode):
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    unknown = [key for key in exact_keys if key not in index_by_key]
    if unknown:
        raise RuntimeError(f"unmapped fallback rows: {unknown[:2]}")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "full_n2048_eigh_calls": full_calls,
        "fallback_indices": sorted({index_by_key[key] for key in exact_keys}),
    }
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, mode: str):
    with patched_leaf(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def full_newton(vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram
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


def paired(baseline, candidate, pairs: int) -> dict:
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        functions = (
            (("baseline", baseline), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("baseline", baseline))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["baseline"] - local["candidate"])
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
def capture_stage_vectors(actual: torch.Tensor):
    capture: dict[str, torch.Tensor] = {}

    def leaf_wrapper(data: torch.Tensor):
        capture["leaf_input"] = data
        output = PRIMARY_LEAF(data)
        capture["e503_vectors"] = output[0]
        return output

    output = sub.spectral_split_eigh_2048(
        actual, **solver_kwargs(leaf_wrapper)
    )
    del output
    if set(capture) != {"leaf_input", "e503_vectors"}:
        raise RuntimeError(f"E503 stage capture failed: {capture.keys()}")

    child_capture: dict[str, torch.Tensor] = {}

    def e208_capture(leaves: torch.Tensor):
        output = ORIGINAL_E208(leaves, final_newton=False)
        child_capture["vectors"] = output[1]
        return output

    capture_leaf = compile_leaf("e690_recursive512_capture_e208", e208_capture)
    output = capture_leaf(capture["leaf_input"])
    del output
    if "vectors" not in child_capture:
        raise RuntimeError("E208 child-stage capture failed")
    return capture["e503_vectors"], child_capture["vectors"]


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "dense2048 recursive n512 leaf Newton ablation",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "primary_cases": [],
        "combo_cases": [],
    }
    actual = matrix_for()
    e503_vectors, e208_vectors = capture_stage_vectors(actual)
    result["leaf_stage24"] = paired(
        lambda: full_newton(e503_vectors), lambda: e503_vectors, 24
    )
    result["e208_child_stage24"] = paired(
        lambda: full_newton(e208_vectors), lambda: e208_vectors, 24
    )
    del e503_vectors, e208_vectors

    primary_safe = True
    production_by_label = {}
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = {
            "raw": raw_audit(data, "production"),
            "guarded": guarded_audit(data, "production"),
        }
        candidate = {
            "raw": raw_audit(data, "skip_e503_newton"),
            "guarded": guarded_audit(data, "skip_e503_newton"),
        }
        fallback_equal = bool(
            candidate["guarded"]["fallback_indices"]
            == production["guarded"]["fallback_indices"]
            and candidate["guarded"]["full_n2048_eigh_calls"]
            == production["guarded"]["full_n2048_eigh_calls"]
        )
        local_safe = bool(
            candidate["raw"]["checker"][0]
            and candidate["raw"]["finite"]
            and candidate["guarded"]["checker"][0]
            and candidate["guarded"]["finite"]
            and fallback_equal
        )
        label = "actual" if rotation is None else f"rotation_{rotation}"
        row = {
            "label": label,
            "production": production,
            "candidate": candidate,
            "fallback_mask_equal": fallback_equal,
            "safe": local_safe,
        }
        result["primary_cases"].append(row)
        production_by_label[label] = production
        primary_safe = primary_safe and local_safe
        print(
            f"primary {label} strict={candidate['raw']['checker'][0]} "
            f"finite={candidate['raw']['finite']} "
            f"guarded={candidate['guarded']['checker'][0]} "
            f"fallback_equal={fallback_equal} "
            f"fallback={candidate['guarded']['fallback_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["primary_parent32"] = paired(
        lambda: parent(actual, "production"),
        lambda: parent(actual, "skip_e503_newton"),
        32,
    )

    combo_safe = None
    if primary_safe:
        combo_safe = True
        for rotation in (None, *ROTATIONS):
            data = actual if rotation is None else matrix_for(rotation)
            label = "actual" if rotation is None else f"rotation_{rotation}"
            candidate = {
                "raw": raw_audit(data, "skip_e503_and_e208_newton"),
                "guarded": guarded_audit(
                    data, "skip_e503_and_e208_newton"
                ),
            }
            production = production_by_label[label]
            fallback_equal = bool(
                candidate["guarded"]["fallback_indices"]
                == production["guarded"]["fallback_indices"]
                and candidate["guarded"]["full_n2048_eigh_calls"]
                == production["guarded"]["full_n2048_eigh_calls"]
            )
            local_safe = bool(
                candidate["raw"]["checker"][0]
                and candidate["raw"]["finite"]
                and candidate["guarded"]["checker"][0]
                and candidate["guarded"]["finite"]
                and fallback_equal
            )
            result["combo_cases"].append(
                {
                    "label": label,
                    "candidate": candidate,
                    "fallback_mask_equal_to_production": fallback_equal,
                    "safe": local_safe,
                }
            )
            combo_safe = combo_safe and local_safe
            print(
                f"combo {label} strict={candidate['raw']['checker'][0]} "
                f"finite={candidate['raw']['finite']} "
                f"guarded={candidate['guarded']['checker'][0]} "
                f"fallback_equal={fallback_equal} "
                f"fallback={candidate['guarded']['fallback_indices']}",
                flush=True,
            )
            if rotation is not None:
                del data
        result["combo_incremental_parent32"] = paired(
            lambda: parent(actual, "skip_e503_newton"),
            lambda: parent(actual, "skip_e503_and_e208_newton"),
            32,
        )
        result["combo_total_parent32"] = paired(
            lambda: parent(actual, "production"),
            lambda: parent(actual, "skip_e503_and_e208_newton"),
            32,
        )
    else:
        result["combo_incremental_parent32"] = None
        result["combo_total_parent32"] = None

    primary_timing = result["primary_parent32"]
    result["primary_gates"] = {
        "strict_finite_and_fallback_equal_actual_plus_4": primary_safe,
        "parent_saving_at_least_0_3_ms": (
            primary_timing["median_paired_saving_ms"] >= 0.3
        ),
        "parent_candidate_wins_at_least_24_of_32": (
            primary_timing["candidate_wins"] >= 24
        ),
    }
    result["primary_decision"] = (
        "GO" if all(result["primary_gates"].values()) else "NO_GO"
    )
    combo_timing = result["combo_total_parent32"]
    result["combo_gates"] = None
    result["combo_decision"] = "NOT_RUN_PRIMARY_UNSAFE"
    if combo_timing is not None:
        result["combo_gates"] = {
            "strict_finite_and_fallback_equal_actual_plus_4": combo_safe,
            "total_parent_saving_at_least_0_3_ms": (
                combo_timing["median_paired_saving_ms"] >= 0.3
            ),
            "total_parent_candidate_wins_at_least_24_of_32": (
                combo_timing["candidate_wins"] >= 24
            ),
        }
        result["combo_decision"] = (
            "GO" if all(result["combo_gates"].values()) else "NO_GO"
        )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e690_dense2048_recursive_leaf_newton.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "primary_decision": result["primary_decision"],
                "leaf_stage_saving_ms": result["leaf_stage24"][
                    "median_paired_saving_ms"
                ],
                "primary_parent_saving_ms": primary_timing[
                    "median_paired_saving_ms"
                ],
                "primary_parent_wins": primary_timing["candidate_wins"],
                "combo_decision": result["combo_decision"],
                "e208_stage_saving_ms": result["e208_child_stage24"][
                    "median_paired_saving_ms"
                ],
                "combo_incremental_parent_saving_ms": (
                    None
                    if result["combo_incremental_parent32"] is None
                    else result["combo_incremental_parent32"][
                        "median_paired_saving_ms"
                    ]
                ),
                "combo_total_parent_saving_ms": (
                    None
                    if combo_timing is None
                    else combo_timing["median_paired_saving_ms"]
                ),
                "combo_total_parent_wins": (
                    None if combo_timing is None else combo_timing["candidate_wins"]
                ),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
