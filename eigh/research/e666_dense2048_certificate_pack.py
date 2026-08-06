"""Pack dense2048 certificate RHS without weakening its repair gate."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._guarded_large_eigh


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    value = source_hash()
    if value != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {value}")


def matrix_for(global_seed=None):
    declared = 224466
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def raw_solver(data, *, low_precision_sign=True):
    def orthogonalize_large(matrix, **kwargs):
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
        rayleigh_values=True,
        low_precision_sign=low_precision_sign,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_large,
        leaf_solver=sub._e503_large_dense_recursive512_leaf,
    )


def boundary(vectors, values):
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
        residual.square().sum(1).sqrt().amax(1)
        / source_probe.square().sum(1).sqrt().amax(1).clamp_min(1.0e-30)
    )
    orthogonality = (
        vectors.mT @ compressed - probes
    ).square().sum(1).sqrt().amax(1)
    selected, selected_values = boundary(vectors, values)
    boundary_residual = (
        data @ selected - selected * selected_values[:, None, :]
    )
    matrix_scale = data.abs().sum(1).amax(1).clamp_min(1.0e-30)
    boundary_score = boundary_residual.abs().sum(1).amax(1) / matrix_scale
    safe = (
        (eigen_score <= 0.025)
        & (orthogonality <= 0.001)
        & (boundary_score <= 0.03)
    )
    return safe, (eigen_score, orthogonality, boundary_score)


@torch.no_grad()
def packed_a_certificate(data, vectors, values, *, pack_q=False):
    batch, n, _ = data.shape
    probes = sub._rademacher_probes(n, 16, data.device)
    probe_rhs = probes[None].expand(batch, -1, -1)
    if pack_q:
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :16]
        compressed_scaled = q_products[:, :, 16:]
    else:
        compressed = vectors @ probes
        compressed_scaled = (vectors * values[:, None, :]) @ probes
    selected, selected_values = boundary(vectors, values)
    products = data @ torch.cat((probe_rhs, compressed, selected), dim=2)
    source_probe = products[:, :, :16]
    residual = products[:, :, 16:32] - compressed_scaled
    boundary_residual = (
        products[:, :, 32:] - selected * selected_values[:, None, :]
    )
    eigen_score = (
        residual.square().sum(1).sqrt().amax(1)
        / source_probe.square().sum(1).sqrt().amax(1).clamp_min(1.0e-30)
    )
    orthogonality = (
        vectors.mT @ compressed - probes
    ).square().sum(1).sqrt().amax(1)
    matrix_scale = data.abs().sum(1).amax(1).clamp_min(1.0e-30)
    boundary_score = boundary_residual.abs().sum(1).amax(1) / matrix_scale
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
    failed = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[failed].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[failed] = exact_vectors
    values[failed] = exact_values
    return vectors, values


def candidate_large(data, *, low_precision_sign=True, pack_q=False):
    try:
        vectors, values = raw_solver(
            data, low_precision_sign=low_precision_sign
        )
    except torch.linalg.LinAlgError:
        exact_values, exact_vectors = torch.linalg.eigh(data)
        return exact_vectors, exact_values
    safe, _ = packed_a_certificate(
        data, vectors, values, pack_q=pack_q
    )
    return repair(data, vectors, values, safe)


@contextmanager
def patched(pack_q):
    sub._guarded_large_eigh = lambda data, low_precision_sign=True: candidate_large(
        data, low_precision_sign=low_precision_sign, pack_q=pack_q
    )
    try:
        yield
    finally:
        sub._guarded_large_eigh = ORIGINAL


def parent(data, variant):
    if variant == "production":
        return sub.custom_kernel(data)
    with patched(variant == "pack_aq"):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(start.elapsed_time(end))
    del output
    return value


def paired(functions, pairs):
    for fn in functions.values():
        fn()
    torch.cuda.synchronize()
    samples = {key: [] for key in functions}
    deltas = {key: [] for key in functions if key != "production"}
    for pair in range(pairs):
        names = list(functions)
        if pair & 1:
            names.reverse()
        row = {}
        for name in names:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        for name in deltas:
            deltas[name].append(row["production"] - row[name])
    return {
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "paired_saving_ms": {
            k: statistics.median(v) for k, v in deltas.items()
        },
        "wins": {k: sum(x > 0 for x in v) for k, v in deltas.items()},
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    assert_hash("start")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default stream required")
    data = matrix_for()
    vectors, values = raw_solver(data)
    safe0, scores0 = production_certificate(data, vectors, values)
    candidates = {}
    for name, pack_q in (("pack_a", False), ("pack_aq", True)):
        safe, scores = packed_a_certificate(
            data, vectors, values, pack_q=pack_q
        )
        candidates[name] = {
            "safe_parity": bool(torch.equal(safe0, safe)),
            "safe_count": int(safe.sum().item()),
            "max_score_delta": [
                float((a - b).abs().max().item())
                for a, b in zip(scores0, scores)
            ],
        }
    stage = paired(
        {
            "production": lambda: production_certificate(data, vectors, values),
            "pack_a": lambda: packed_a_certificate(
                data, vectors, values, pack_q=False
            ),
            "pack_aq": lambda: packed_a_certificate(
                data, vectors, values, pack_q=True
            ),
        },
        24,
    )
    best = max(stage["paired_saving_ms"], key=stage["paired_saving_ms"].get)
    checks = []
    for seed in (None,) + ROTATIONS:
        local = matrix_for(seed)
        production = parent(local, "production")
        candidate = parent(local, best)
        checks.append({
            "seed": seed,
            "production": check_implementation(local, production),
            "candidate": check_implementation(local, candidate),
        })
        assert_hash(f"seed_{seed}")
    parent_result = None
    if (
        stage["paired_saving_ms"][best] >= 0.2
        and all(row["candidate"][0] for row in checks)
    ):
        parent_result = paired(
            {
                "production": lambda: parent(data, "production"),
                "candidate": lambda: parent(data, best),
            },
            24,
        )
    result = {
        "experiment": "E666 dense2048 certificate RHS packing",
        "source_hash": EXPECTED_HASH,
        "candidates": candidates,
        "stage24": stage,
        "best": best,
        "checks": checks,
        "parent24": parent_result,
        "promote": bool(
            parent_result is not None
            and parent_result["paired_saving_ms"]["candidate"] >= 0.2
        ),
        "source_hash_after": source_hash(),
    }
    if result["source_hash_after"] != EXPECTED_HASH:
        raise RuntimeError("source drift")
    (ROOT / "results/e666_dense2048_certificate_pack.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
