"""Replace E549's two cubic polar steps with one quintic polar polynomial."""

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


EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_OWNED = sub._e549_owned_exact1024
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


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def profile_masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact


@torch.no_grad()
def quintic_polar(vectors: torch.Tensor) -> torch.Tensor:
    """Fifth-order inverse-square-root polynomial around Q.T@Q == I."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = vectors.mT @ vectors
        gram2 = gram @ gram
        gram2.mul_(0.375)
        gram2.add_(gram, alpha=-1.25)
        gram2.diagonal(dim1=-2, dim2=-1).add_(1.875)
        return vectors @ gram2
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def candidate_owned(matrix: torch.Tensor):
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    if not bool(native_band.any()):
        band, panels = sub.dense_to_band32(
            matrix,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
        )
        dense_count = matrix.shape[0]
    else:
        dense_input = matrix[dense_mask].contiguous()
        band_input = matrix[native_band].contiguous()
        if dense_input.shape[0]:
            reduced, panels = sub.dense_to_band32(
                dense_input,
                precision="tf32",
                save_panels=True,
                symmetric_update=True,
            )
        else:
            reduced, panels = dense_input, []
        band = torch.cat((reduced, band_input), dim=0)
        dense_count = dense_input.shape[0]

    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    vectors = quintic_polar(vectors)
    if dense_count:
        dense_vectors = sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(), panels, precision="highest"
        )
    else:
        dense_vectors = vectors[:0]
    if not bool(native_band.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@contextmanager
def patched(candidate: bool):
    if candidate:
        sub._e549_owned_exact1024 = candidate_owned
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def exact(data: torch.Tensor, candidate: bool):
    return candidate_owned(data) if candidate else ORIGINAL_OWNED(data)


def finite(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def audit(data: torch.Tensor, candidate: bool) -> dict:
    exact_mask = profile_masks(data)[3]
    exact_data = data[exact_mask].contiguous()
    exact_output = exact(exact_data, candidate)
    exact_record = {
        "shape": list(exact_data.shape),
        "checker": check_implementation(exact_data, exact_output),
        "finite": finite(exact_output),
    }
    del exact_output

    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    fallback_keys: list[tuple[float, float, float]] = []

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            fallback_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched(candidate):
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    if any(key not in index_by_key for key in fallback_keys):
        raise RuntimeError("unmapped fallback row")
    parent_record = {
        "checker": check_implementation(data, output),
        "finite": finite(output),
        "fallback_indices": sorted({index_by_key[key] for key in fallback_keys}),
    }
    del output
    return {"exact": exact_record, "parent": parent_record}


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


@torch.no_grad()
def paired(data: torch.Tensor, *, use_parent: bool, pairs: int) -> dict:
    runner = parent if use_parent else exact
    local = data if use_parent else data[profile_masks(data)[3]].contiguous()
    production = lambda: runner(local, False)
    candidate = lambda: runner(local, True)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "quintic": []}
    savings = []
    for pair in range(pairs):
        order = (("production", production), ("quintic", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        durations = {}
        for name, function in order:
            durations[name] = elapsed(function)
            samples[name].append(durations[name])
        savings.append(durations["production"] - durations["quintic"])
        print(
            f"{'parent' if use_parent else 'exact'} {pair + 1:02d}/{pairs} "
            f"prod={durations['production']:.6f} cand={durations['quintic']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "median_ms": {key: statistics.median(value) for key, value in samples.items()},
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E710 mixed1024 exact31 quintic polar",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "cases": [],
    }
    actual = matrix_for()
    all_safe = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = audit(data, False)
        candidate = audit(data, True)
        fallback_equal = (
            production["parent"]["fallback_indices"]
            == candidate["parent"]["fallback_indices"]
        )
        safe = bool(
            candidate["exact"]["checker"][0]
            and candidate["exact"]["finite"]
            and candidate["parent"]["checker"][0]
            and candidate["parent"]["finite"]
            and fallback_equal
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidate": candidate,
            "fallback_mask_equal": fallback_equal,
            "safe": safe,
        }
        result["cases"].append(row)
        all_safe = all_safe and safe
        print(
            f"{row['label']} safe={safe} exact={candidate['exact']['checker']} "
            f"parent={candidate['parent']['checker']} fallback_equal={fallback_equal}",
            flush=True,
        )
        if rotation is not None:
            del data

    if all_safe:
        result["exact24"] = paired(actual, use_parent=False, pairs=24)
        result["parent32"] = paired(actual, use_parent=True, pairs=32)
        timing = result["parent32"]
        go = bool(
            timing["median_paired_saving_ms"] >= 0.3
            and timing["candidate_wins"] >= 20
        )
    else:
        go = False
    result["gates"] = {
        "strict_finite_fallback_equal_actual_plus_4": all_safe,
        "parent_saving_at_least_0_3_ms": bool(
            all_safe and result["parent32"]["median_paired_saving_ms"] >= 0.3
        ),
        "candidate_wins_at_least_20_of_32": bool(
            all_safe and result["parent32"]["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO" if go else "NO_GO"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e710_mixed1024_quintic_polar.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "gates": result["gates"]}, indent=2))


if __name__ == "__main__":
    main()
