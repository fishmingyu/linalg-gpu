"""Research-only audit of dense2048's final full A@Q Rayleigh pass."""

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


EXPECTED_HASH = "302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
BOUNDARIES = (512, 1024, 1536)
WINDOWS = (2, 4, 8, 16, 32, 64, 96, 128)
ORIGINAL = sub.spectral_split_eigh_2048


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
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


def orthogonalize_large(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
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


def solver_kwargs(rayleigh_values: bool) -> dict:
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
        "rayleigh_values": rayleigh_values,
        "low_precision_sign": True,
        "asymmetric_high_iterations": 1,
        "asymmetric_direct_complement": False,
        "asymmetric_normalize_high": False,
        "orthogonalize_fn": orthogonalize_large,
        "leaf_solver": sub._e503_large_dense_recursive512_leaf,
    }


@torch.no_grad()
def direct(data: torch.Tensor, rayleigh_values: bool):
    return ORIGINAL(data, **solver_kwargs(rayleigh_values))


@torch.no_grad()
def window_repair(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    width: int,
):
    vectors = vectors.clone()
    values = values.clone()
    for center in BOUNDARIES:
        begin, end = center - width, center + width
        window = vectors[:, :, begin:end]
        projected = window.mT @ data @ window
        local_values, rotation = torch.linalg.eigh(projected)
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, vectors.shape[1], -1)
    )
    return vectors, values


@contextmanager
def patched(width: int | None):
    def candidate(data, *args, **kwargs):
        kwargs["rayleigh_values"] = False
        vectors, values = ORIGINAL(data, *args, **kwargs)
        if width is not None:
            vectors, values = window_repair(data, vectors, values, width)
        return vectors, values

    sub.spectral_split_eigh_2048 = candidate
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, width: int | None | str):
    if width == "production":
        return sub.custom_kernel(data)
    with patched(width):
        return sub.custom_kernel(data)


@torch.no_grad()
def counted_parent(data: torch.Tensor, width: int | None | str) -> dict:
    original_eigh = torch.linalg.eigh
    fallback = {"full_n2048_calls": 0, "full_n2048_rows": 0}

    def counted(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            fallback["full_n2048_calls"] += 1
            fallback["full_n2048_rows"] += int(matrix.shape[0])
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        output = parent(data, width)
    finally:
        torch.linalg.eigh = original_eigh
    checker = check_implementation(data, output)
    del output
    return {"checker": checker, "fallback": fallback}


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
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def error_localization(
    data: torch.Tensor, vectors: torch.Tensor, split_values: torch.Tensor
) -> dict:
    aq = data @ vectors
    rayleigh = (vectors * aq).sum(dim=1)
    value_error = (split_values - rayleigh).abs()
    residual = (aq - vectors * split_values[:, None, :]).square().sum(dim=1).sqrt()
    top_value = value_error.argmax(dim=1)
    top_residual = residual.argmax(dim=1)

    def distances(indices):
        return [
            min(abs(int(index) - boundary) for boundary in BOUNDARIES)
            for index in indices.tolist()
        ]

    total_energy = value_error.square().sum().clamp_min(1.0e-30)
    boundary_energy = {}
    for width in WINDOWS:
        mask = torch.zeros(2048, device=data.device, dtype=torch.bool)
        for boundary in BOUNDARIES:
            mask[boundary - width : boundary + width] = True
        boundary_energy[str(width)] = float(
            (value_error[:, mask].square().sum() / total_energy).item()
        )
    return {
        "value_error_max": float(value_error.amax().item()),
        "value_error_mean": float(value_error.mean().item()),
        "residual_norm_max": float(residual.amax().item()),
        "top_value_error_columns": top_value.tolist(),
        "top_value_error_boundary_distances": distances(top_value),
        "top_residual_columns": top_residual.tolist(),
        "top_residual_boundary_distances": distances(top_residual),
        "value_error_energy_fraction_in_boundary_windows": boundary_energy,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "dense2048 final full-Rayleigh elimination",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "cases": [],
        "window_search": [],
    }
    actual = matrix_for()
    actual_vectors, actual_split_values = direct(actual, False)
    actual_direct_checker = check_implementation(
        actual, (actual_vectors, actual_split_values)
    )
    result["actual_error_localization"] = error_localization(
        actual, actual_vectors, actual_split_values
    )
    full_stage = paired(
        {
            "production": lambda: (
                actual_vectors * (actual @ actual_vectors)
            ).sum(dim=1),
            "candidate": lambda: actual_split_values,
        },
        24,
    )
    result["full_rayleigh_stage24"] = full_stage
    del actual_vectors, actual_split_values

    base_pass = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        direct_output = direct(data, False)
        direct_checker = check_implementation(data, direct_output)
        production = counted_parent(data, "production")
        candidate = counted_parent(data, None)
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "direct_no_rayleigh_checker": direct_checker,
            "production": production,
            "candidate": candidate,
        }
        result["cases"].append(row)
        local_ok = bool(
            direct_checker[0]
            and production["checker"][0]
            and candidate["checker"][0]
            and candidate["fallback"] == production["fallback"]
        )
        base_pass = base_pass and local_ok
        print(
            f"{row['label']} direct={direct_checker[0]} "
            f"guarded={candidate['checker'][0]} "
            f"prod_fallback={production['fallback']} "
            f"cand_fallback={candidate['fallback']}",
            flush=True,
        )
        del direct_output
        if rotation is not None:
            del data

    selected_width = None
    if not base_pass:
        for width in WINDOWS:
            width_ok = True
            width_rows = []
            for rotation in (None, *ROTATIONS):
                data = actual if rotation is None else matrix_for(rotation)
                candidate = counted_parent(data, width)
                production_fallback = next(
                    row["production"]["fallback"]
                    for row in result["cases"]
                    if row["label"]
                    == ("actual" if rotation is None else f"rotation_{rotation}")
                )
                width_rows.append(
                    {
                        "label": "actual" if rotation is None else f"rotation_{rotation}",
                        "candidate": candidate,
                    }
                )
                width_ok = width_ok and bool(
                    candidate["checker"][0]
                    and candidate["fallback"] == production_fallback
                )
                if rotation is not None:
                    del data
            result["window_search"].append(
                {"width_each_side": width, "cases": width_rows, "passed": width_ok}
            )
            print(f"window={width} passed={width_ok}", flush=True)
            if width_ok:
                selected_width = width
                break

    candidate_mode = None if base_pass else selected_width
    parent24 = None
    if base_pass or selected_width is not None:
        parent24 = paired(
            {
                "production": lambda: parent(actual, "production"),
                "candidate": lambda: parent(actual, candidate_mode),
            },
            24,
        )
        print(
            f"parent24 mode={candidate_mode} save="
            f"{parent24['median_paired_saving_ms']:.6f}ms "
            f"wins={parent24['wins']}/24",
            flush=True,
        )

    result["actual_direct_no_rayleigh_checker"] = actual_direct_checker
    result["selected_window_width_each_side"] = selected_width
    result["candidate_mode"] = (
        "no_rayleigh" if base_pass else f"boundary_window_{selected_width}"
    )
    result["parent24"] = parent24
    result["gate"] = bool(
        parent24 is not None
        and parent24["median_paired_saving_ms"] >= 1.0
        and parent24["wins"] >= 18
    )
    result["decision"] = "GO" if result["gate"] else "NO_GO"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e678_dense2048_no_rayleigh.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "mode": result["candidate_mode"],
        "parent_saving_ms": None if parent24 is None else parent24["median_paired_saving_ms"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
