"""Pack dense2048 guard RHS products on the current no-Rayleigh stack."""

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


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_GUARD = sub._guarded_large_eigh
ORIGINAL_EIGH = torch.linalg.eigh
VARIANTS = ("pack_a", "pack_aq")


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
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def raw_solver(data: torch.Tensor, *, low_precision_sign: bool = True):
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

    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=False,
        low_precision_sign=low_precision_sign,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_large,
        leaf_solver=sub._e503_large_dense_recursive512_leaf,
    )


def boundary(vectors: torch.Tensor, values: torch.Tensor):
    n = vectors.shape[-1]
    centers = torch.tensor(
        (n // 4, n // 2, 3 * n // 4), device=vectors.device
    )
    offsets = torch.arange(-2, 2, device=vectors.device)
    indices = (centers[:, None] + offsets[None, :]).reshape(-1)
    return (
        vectors.index_select(2, indices),
        values.index_select(1, indices),
    )


@torch.no_grad()
def production_certificate(data, vectors, values):
    _, n, _ = data.shape
    probes = sub._rademacher_probes(n, 16, data.device)
    source_probe = data @ probes
    compressed = vectors @ probes
    compressed_scaled = (vectors * values[:, None, :]) @ probes
    residual = data @ compressed - compressed_scaled
    eigen_score = (
        residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )
    orthogonality = (
        vectors.mT @ compressed - probes
    ).square().sum(dim=1).sqrt().amax(dim=1)
    selected, selected_values = boundary(vectors, values)
    boundary_residual = (
        data @ selected - selected * selected_values[:, None, :]
    )
    boundary_score = (
        boundary_residual.abs().sum(dim=1).amax(dim=1)
        / data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    )
    safe = (
        (eigen_score <= 0.025)
        & (orthogonality <= 0.001)
        & (boundary_score <= 0.03)
    )
    return safe, (eigen_score, orthogonality, boundary_score)


@torch.no_grad()
def packed_certificate(data, vectors, values, variant: str):
    batch, n, _ = data.shape
    probes = sub._rademacher_probes(n, 16, data.device)
    probe_rhs = probes[None].expand(batch, -1, -1)
    if variant == "pack_aq":
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :16]
        compressed_scaled = q_products[:, :, 16:]
    elif variant == "pack_a":
        compressed = vectors @ probes
        compressed_scaled = (vectors * values[:, None, :]) @ probes
    else:
        raise ValueError(variant)
    selected, selected_values = boundary(vectors, values)
    products = data @ torch.cat((probe_rhs, compressed, selected), dim=2)
    source_probe = products[:, :, :16]
    residual = products[:, :, 16:32] - compressed_scaled
    boundary_residual = (
        products[:, :, 32:] - selected * selected_values[:, None, :]
    )
    eigen_score = (
        residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )
    orthogonality = (
        vectors.mT @ compressed - probes
    ).square().sum(dim=1).sqrt().amax(dim=1)
    boundary_score = (
        boundary_residual.abs().sum(dim=1).amax(dim=1)
        / data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    )
    safe = (
        (eigen_score <= 0.025)
        & (orthogonality <= 0.001)
        & (boundary_score <= 0.03)
    )
    return safe, (eigen_score, orthogonality, boundary_score)


@torch.no_grad()
def repair(data, vectors, values, safe):
    if bool(safe.all().item()):
        return vectors, values
    fallback = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[fallback].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[fallback] = exact_vectors
    values[fallback] = exact_values
    return vectors, values


@torch.no_grad()
def candidate_large(data, *, low_precision_sign=True, variant: str):
    try:
        vectors, values = raw_solver(
            data, low_precision_sign=low_precision_sign
        )
    except torch.linalg.LinAlgError:
        exact_values, exact_vectors = torch.linalg.eigh(data)
        return exact_vectors, exact_values
    safe, _ = packed_certificate(data, vectors, values, variant)
    return repair(data, vectors, values, safe)


@contextmanager
def patched(variant: str | None):
    if variant is not None:
        sub._guarded_large_eigh = (
            lambda data, low_precision_sign=True: candidate_large(
                data,
                low_precision_sign=low_precision_sign,
                variant=variant,
            )
        )
    try:
        yield
    finally:
        sub._guarded_large_eigh = ORIGINAL_GUARD


def score_comparison(reference, candidate) -> dict:
    return {
        "bitwise_equal": [
            bool(torch.equal(left, right))
            for left, right in zip(reference, candidate)
        ],
        "max_abs_delta": [
            float((left - right).abs().amax().item())
            for left, right in zip(reference, candidate)
        ],
        "max_relative_delta": [
            float(
                (
                    (left - right).abs()
                    / left.abs().clamp_min(1.0e-30)
                ).amax().item()
            )
            for left, right in zip(reference, candidate)
        ],
    }


def finite_output(output) -> bool:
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
def audited_parent(data: torch.Tensor, variant: str | None) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    exact_keys: list[tuple[float, float, float]] = []
    calls = 0

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        nonlocal calls
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            calls += 1
            exact_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched(variant):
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
def parent(data: torch.Tensor, variant: str | None):
    with patched(variant):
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


def paired(functions: dict, pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = {name: [] for name in functions if name != "production"}
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        for name in savings:
            savings[name].append(local["production"] - local[name])
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": {
            name: statistics.median(values) for name, values in savings.items()
        },
        "candidate_wins": {
            name: sum(value > 0.0 for value in values)
            for name, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E726 dense2048 output-guard RHS packing",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "static_audit": {
            "current_guard_already_packed": False,
            "separate_a_products": [
                "data@probes[16]",
                "data@compressed_vectors[16]",
                "data@boundary_vectors[12]",
            ],
            "retained": [
                "16 probes and 12 boundary columns",
                "score formulas and thresholds",
                "orthogonality calculation",
                "safe synchronization and exact fallback",
            ],
        },
        "score_parity": [],
        "parent_checks": [],
    }
    actual = matrix_for()
    all_score_safe = {variant: True for variant in VARIANTS}
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        vectors, values = raw_solver(data)
        reference_safe, reference_scores = production_certificate(
            data, vectors, values
        )
        variants = {}
        for variant in VARIANTS:
            safe, scores = packed_certificate(data, vectors, values, variant)
            safe_equal = bool(torch.equal(reference_safe, safe))
            comparison = score_comparison(reference_scores, scores)
            variants[variant] = {
                "safe_equal": safe_equal,
                "production_safe_indices": torch.nonzero(
                    reference_safe, as_tuple=False
                ).flatten().tolist(),
                "candidate_safe_indices": torch.nonzero(
                    safe, as_tuple=False
                ).flatten().tolist(),
                "score_comparison": comparison,
            }
            all_score_safe[variant] = all_score_safe[variant] and safe_equal
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "raw_checker": check_implementation(data, (vectors, values)),
            "raw_finite": finite_output((vectors, values)),
            "variants": variants,
        }
        result["score_parity"].append(row)
        print(
            f"scores {row['label']} "
            + " ".join(
                f"{variant}:safe={variants[variant]['safe_equal']} "
                f"abs={variants[variant]['score_comparison']['max_abs_delta']}"
                for variant in VARIANTS
            ),
            flush=True,
        )
        del vectors, values
        if rotation is not None:
            del data

    stage_vectors, stage_values = raw_solver(actual)
    result["stage24"] = paired(
        {
            "production": lambda: production_certificate(
                actual, stage_vectors, stage_values
            ),
            "pack_a": lambda: packed_certificate(
                actual, stage_vectors, stage_values, "pack_a"
            ),
            "pack_aq": lambda: packed_certificate(
                actual, stage_vectors, stage_values, "pack_aq"
            ),
        },
        24,
    )
    del stage_vectors, stage_values
    eligible = [variant for variant in VARIANTS if all_score_safe[variant]]
    if not eligible:
        raise RuntimeError("no safe packed guard variant")
    selected = max(
        eligible,
        key=lambda variant: result["stage24"]["median_paired_saving_ms"][variant],
    )
    result["selected_variant"] = selected

    all_parent_safe = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = audited_parent(data, None)
        candidate = audited_parent(data, selected)
        fallback_equal = bool(
            production["fallback_indices"] == candidate["fallback_indices"]
            and production["full_n2048_eigh_calls"]
            == candidate["full_n2048_eigh_calls"]
        )
        safe = bool(
            production["checker"][0]
            and production["finite"]
            and candidate["checker"][0]
            and candidate["finite"]
            and fallback_equal
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidate": candidate,
            "fallback_mask_equal": fallback_equal,
            "safe": safe,
        }
        result["parent_checks"].append(row)
        all_parent_safe = all_parent_safe and safe
        print(
            f"parent {row['label']} strict={candidate['checker'][0]} "
            f"finite={candidate['finite']} fallback_equal={fallback_equal} "
            f"fallback={candidate['fallback_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["parent32"] = paired(
        {
            "production": lambda: parent(actual, None),
            "candidate": lambda: parent(actual, selected),
        },
        32,
    )
    timing = result["parent32"]
    saving = timing["median_paired_saving_ms"]["candidate"]
    wins = timing["candidate_wins"]["candidate"]
    result["gates"] = {
        "actual_plus_4_score_safe_parity": all_score_safe[selected],
        "actual_plus_4_strict_finite_fallback_equal": all_parent_safe,
        "parent_saving_at_least_0_15_ms": saving >= 0.15,
        "parent_wins_at_least_24_of_32": wins >= 24,
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e726_dense2048_guard_pack.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "selected": selected,
        "stage_saving_ms": result["stage24"]["median_paired_saving_ms"][selected],
        "stage_wins": result["stage24"]["candidate_wins"][selected],
        "parent_saving_ms": saving,
        "parent_wins": wins,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
