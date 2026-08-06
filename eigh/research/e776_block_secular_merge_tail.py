"""E776: batched block-secular merge-tail profile and Torch reordering.

Correct 38-step FP64 roots are precomputed and excluded from component
timings.  The measured tail begins with the final 64x64 secular null vector
and ends after four FP32 polar steps plus Rayleigh values.  This file is
research-only and never patches submission.py.
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e765_block_secular_deflation as e765
from research.e757_block_secular_cluster_repair import setup
from utils import clear_l2_cache


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
EXPECTED_GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e776_block_secular_merge_tail.json"
LOG = ROOT / "results/e776_block_secular_merge_tail.log"
NULL_CHUNKS = (32, 64, 128, 256)
PROFILE_REPEATS = 7
FULL_REPEATS = 5
LOG_LINES: list[str] = []


@dataclass
class Cache:
    exact: torch.Tensor
    native: torch.Tensor
    dense: torch.Tensor
    panels: list
    truncated: torch.Tensor
    q0: torch.Tensor
    q1: torch.Tensor
    diagonal: torch.Tensor
    weights: torch.Tensor
    order: torch.Tensor
    left_positions: torch.Tensor
    right_positions: torch.Tensor
    roots: torch.Tensor
    coupling: torch.Tensor
    spans: torch.Tensor
    adaptive: torch.Tensor
    root_intervals: list[float]


def emit(message: str) -> None:
    print(message, flush=True)
    LOG_LINES.append(message)


def write_log() -> None:
    LOG.write_text("\n".join(LOG_LINES) + "\n")


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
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
        raise RuntimeError(f"foreign GPU3 processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def timed(function, repeats: int) -> dict:
    output = function()
    del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "repeats": repeats,
    }


@torch.no_grad()
def build_cache() -> tuple[Cache, dict]:
    begin = time.perf_counter()
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    index = torch.arange(1024, device=band.device)
    keep = (index[:, None] - index[None, :]).abs() <= 32
    truncated = torch.where(keep[None], band, 0.0)
    diagonals = []
    weights = []
    orders = []
    left_positions = []
    right_positions = []
    roots = []
    intervals = []
    adaptive = []
    old_steps = e765.STEPS
    old_newton = e765.NEWTON_STEPS
    e765.STEPS = 38
    e765.NEWTON_STEPS = 0
    try:
        for matrix in range(truncated.shape[0]):
            local = truncated[matrix]
            corner = local[480:512, 512:544].double()
            raw_weights = torch.zeros(
                (1024, 64), device=local.device, dtype=torch.float64
            )
            raw_weights[:512, :32] = q0[matrix, 480:512].mT.double()
            raw_weights[512:, 32:] = (
                q1[matrix, :32].mT.double() @ corner.mT
            )
            raw_diagonal = torch.cat((l0[matrix], l1[matrix])).double()
            order = raw_diagonal.argsort()
            diagonal = raw_diagonal[order].contiguous()
            weight = raw_weights[order].contiguous()
            value, interval = e765.roots64(
                local, diagonal, weight, coupling
            )
            # Derive E765's per-row threshold selection outside all timings.
            _, _, _, deflated, orthogonality = e765.solve_one(
                local,
                q0[matrix],
                q1[matrix],
                l0[matrix],
                l1[matrix],
                coupling,
            )
            adaptive.append(deflated < 200 and orthogonality > 0.5)
            diagonals.append(diagonal)
            weights.append(weight)
            orders.append(order)
            left_positions.append(
                torch.nonzero(order < 512, as_tuple=False)[:, 0]
            )
            right_positions.append(
                torch.nonzero(order >= 512, as_tuple=False)[:, 0]
            )
            roots.append(value)
            intervals.append(interval)
    finally:
        e765.STEPS = old_steps
        e765.NEWTON_STEPS = old_newton
    roots_tensor = torch.stack(roots).contiguous()
    cache = Cache(
        exact=exact,
        native=native,
        dense=dense,
        panels=panels,
        truncated=truncated,
        q0=q0.contiguous(),
        q1=q1.contiguous(),
        diagonal=torch.stack(diagonals).contiguous(),
        weights=torch.stack(weights).contiguous(),
        order=torch.stack(orders).contiguous(),
        left_positions=torch.stack(left_positions).contiguous(),
        right_positions=torch.stack(right_positions).contiguous(),
        roots=roots_tensor,
        coupling=coupling.contiguous(),
        spans=(roots_tensor[:, -1] - roots_tensor[:, 0]).clamp_min(1.0),
        adaptive=torch.tensor(adaptive, device=band.device, dtype=torch.bool),
        root_intervals=intervals,
    )
    torch.cuda.synchronize()
    metadata = {
        "wall_seconds": time.perf_counter() - begin,
        "root_precision": "FP64",
        "root_steps": 38,
        "root_interval_max": max(intervals),
        "adaptive_rows": cache.adaptive.nonzero(as_tuple=False)[:, 0].cpu().tolist(),
        "excluded_from_tail_timings": True,
    }
    return cache, metadata


@torch.no_grad()
def final_null_vectors(cache: Cache, chunk: int) -> torch.Tensor:
    batch = cache.roots.shape[0]
    # ``diagonal`` and ``weights`` are globally pole-sorted, so left/right
    # half rows are interleaved.  Gather their original supports through the
    # sorted positions; slicing the first/last 512 rows is incorrect.
    left_weights = cache.weights[:, :, :32].gather(
        1, cache.left_positions[:, :, None].expand(-1, -1, 32)
    )
    right_weights = cache.weights[:, :, 32:].gather(
        1, cache.right_positions[:, :, None].expand(-1, -1, 32)
    )
    left_diagonal = cache.diagonal.gather(1, cache.left_positions)
    right_diagonal = cache.diagonal.gather(1, cache.right_positions)
    left_t = left_weights.transpose(1, 2)
    right_t = right_weights.transpose(1, 2)
    outputs = []
    for start in range(0, 1024, chunk):
        stop = min(start + chunk, 1024)
        local_roots = cache.roots[:, start:stop]
        raw_left = left_diagonal[:, None, :] - local_roots[:, :, None]
        raw_right = right_diagonal[:, None, :] - local_roots[:, :, None]
        floor = 1.0e-12 * cache.spans[:, None, None]
        left_denominator = torch.where(
            raw_left.abs() < floor,
            torch.where(raw_left >= 0.0, floor, -floor),
            raw_left,
        )
        right_denominator = torch.where(
            raw_right.abs() < floor,
            torch.where(raw_right >= 0.0, floor, -floor),
            raw_right,
        )
        left = torch.matmul(
            left_t[:, None] / left_denominator[:, :, None, :],
            left_weights[:, None],
        )
        right = torch.matmul(
            right_t[:, None] / right_denominator[:, :, None, :],
            right_weights[:, None],
        )
        local_count = stop - start
        secular = cache.coupling[None, None].expand(
            batch, local_count, -1, -1
        ).clone()
        secular[:, :, :32, :32].add_(left)
        secular[:, :, 32:, 32:].add_(right)
        secular_values, secular_vectors = torch.linalg.eigh(secular)
        null_index = secular_values.abs().argmin(dim=2)
        selected = secular_vectors.gather(
            3,
            null_index[:, :, None, None].expand(-1, -1, 64, 1),
        ).squeeze(3)
        outputs.append(selected)
    return torch.cat(outputs, dim=1).contiguous()


def _secular_block_chunk(
    cache: Cache,
    start: int,
    stop: int,
    left_weights: torch.Tensor,
    right_weights: torch.Tensor,
    left_diagonal: torch.Tensor,
    right_diagonal: torch.Tensor,
):
    local_roots = cache.roots[:, start:stop]
    raw_left = left_diagonal[:, None, :] - local_roots[:, :, None]
    raw_right = right_diagonal[:, None, :] - local_roots[:, :, None]
    floor = 1.0e-12 * cache.spans[:, None, None]
    left_denominator = torch.where(
        raw_left.abs() < floor,
        torch.where(raw_left >= 0.0, floor, -floor),
        raw_left,
    )
    right_denominator = torch.where(
        raw_right.abs() < floor,
        torch.where(raw_right >= 0.0, floor, -floor),
        raw_right,
    )
    left = torch.matmul(
        left_weights.transpose(1, 2)[:, None]
        / left_denominator[:, :, None, :],
        left_weights[:, None],
    )
    right = torch.matmul(
        right_weights.transpose(1, 2)[:, None]
        / right_denominator[:, :, None, :],
        right_weights[:, None],
    )
    return left, right


def _half_support(cache: Cache):
    left_weights = cache.weights[:, :, :32].gather(
        1, cache.left_positions[:, :, None].expand(-1, -1, 32)
    )
    right_weights = cache.weights[:, :, 32:].gather(
        1, cache.right_positions[:, :, None].expand(-1, -1, 32)
    )
    left_diagonal = cache.diagonal.gather(1, cache.left_positions)
    right_diagonal = cache.diagonal.gather(1, cache.right_positions)
    return left_weights, right_weights, left_diagonal, right_diagonal


@torch.no_grad()
def secular_blocks(cache: Cache, chunk: int):
    support = _half_support(cache)
    left_chunks = []
    right_chunks = []
    for start in range(0, 1024, chunk):
        stop = min(start + chunk, 1024)
        left, right = _secular_block_chunk(
            cache, start, stop, *support
        )
        left_chunks.append(left)
        right_chunks.append(right)
    return (
        torch.cat(left_chunks, dim=1).contiguous(),
        torch.cat(right_chunks, dim=1).contiguous(),
    )


def _fixed_rhs(
    batch: int, start: int, stop: int, width: int, device
) -> torch.Tensor:
    roots = torch.arange(start, stop, device=device, dtype=torch.int64)
    matrices = torch.arange(batch, device=device, dtype=torch.int64)
    rows = torch.arange(width, device=device, dtype=torch.int64)
    code = (
        matrices[:, None, None] * 1024 * 1103515245
        + roots[None, :, None] * 1103515245
        + rows[None, None, :] * 12345
        + 17
    )
    return torch.where(
        ((code >> 16) & 1) == 0,
        torch.ones((), device=device, dtype=torch.float64),
        -torch.ones((), device=device, dtype=torch.float64),
    )[..., None]


@torch.no_grad()
def final_null_lu64(
    cache: Cache,
    chunk: int,
    *,
    ridge: float,
    iterations: int,
) -> torch.Tensor:
    support = _half_support(cache)
    batch = cache.roots.shape[0]
    identity = torch.eye(64, device=cache.roots.device, dtype=torch.float64)
    outputs = []
    for start in range(0, 1024, chunk):
        stop = min(start + chunk, 1024)
        left, right = _secular_block_chunk(
            cache, start, stop, *support
        )
        count = stop - start
        secular = cache.coupling[None, None].expand(
            batch, count, -1, -1
        ).clone()
        secular[:, :, :32, :32].add_(left)
        secular[:, :, 32:, 32:].add_(right)
        scale = secular.abs().amax(dim=(2, 3)).clamp_min(1.0)
        matrix = secular / scale[:, :, None, None]
        if ridge:
            matrix = matrix + ridge * identity
        lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
        rhs = _fixed_rhs(batch, start, stop, 64, matrix.device)
        vector = rhs
        for _ in range(iterations):
            vector = torch.linalg.lu_solve(lu, pivots, vector)
            vector = vector / vector.norm(dim=2, keepdim=True)
        # Preserve non-finite information for the checker rather than hiding
        # a singular LU factorization.
        vector = vector.masked_fill(
            (info != 0)[:, :, None, None], float("nan")
        )
        outputs.append(vector.squeeze(3))
    return torch.cat(outputs, dim=1).contiguous()


@torch.no_grad()
def final_null_schur32(
    cache: Cache,
    chunk: int,
    *,
    ridge: float,
    iterations: int,
) -> torch.Tensor:
    support = _half_support(cache)
    batch = cache.roots.shape[0]
    eye32 = torch.eye(32, device=cache.roots.device, dtype=torch.float64)
    outputs = []
    for start in range(0, 1024, chunk):
        stop = min(start + chunk, 1024)
        left, right = _secular_block_chunk(
            cache, start, stop, *support
        )
        # Normalize the full [[A,I],[I,B]] system before eliminating the
        # second half.  The off-diagonal scalar is c=1/scale.
        scale = torch.maximum(
            left.abs().amax(dim=(2, 3)),
            right.abs().amax(dim=(2, 3)),
        ).clamp_min(1.0)
        a = left / scale[:, :, None, None] + ridge * eye32
        b = right / scale[:, :, None, None] + ridge * eye32
        c = scale.reciprocal()
        matrix = (
            c[:, :, None, None].square() * eye32
            - torch.matmul(b, a)
        )
        lu, pivots, info = torch.linalg.lu_factor_ex(matrix)
        vector = _fixed_rhs(batch, start, stop, 64, matrix.device)
        for _ in range(iterations):
            r1 = vector[:, :, :32]
            r2 = vector[:, :, 32:]
            rhs = c[:, :, None, None] * r2 - torch.matmul(b, r1)
            x = torch.linalg.lu_solve(lu, pivots, rhs)
            y = (r1 - torch.matmul(a, x)) / c[:, :, None, None]
            vector = torch.cat((x, y), dim=2)
            vector = vector / vector.norm(dim=2, keepdim=True)
        vector = vector.masked_fill(
            (info != 0)[:, :, None, None], float("nan")
        )
        outputs.append(vector.squeeze(3))
    return torch.cat(outputs, dim=1).contiguous()


@torch.no_grad()
def rational_vectors(cache: Cache, null_vectors: torch.Tensor):
    raw_denominator = (
        cache.diagonal[:, None, :] - cache.roots[:, :, None]
    )
    floor = 1.0e-12 * cache.spans[:, None, None]
    denominator = torch.where(
        raw_denominator.abs() < floor,
        torch.where(raw_denominator >= 0.0, floor, -floor),
        raw_denominator,
    )
    image = torch.bmm(
        cache.weights,
        null_vectors.transpose(1, 2),
    ).transpose(1, 2)
    spectral = (-image / denominator).contiguous()
    spectral.div_(spectral.norm(dim=2, keepdim=True))
    pole_distance, pole_index = raw_denominator.abs().min(dim=2)
    return spectral, pole_distance, pole_index


@torch.no_grad()
def deflate_vectors(
    cache: Cache,
    spectral: torch.Tensor,
    pole_distance: torch.Tensor,
    pole_index: torch.Tensor,
):
    pole_norm = cache.weights.norm(dim=2)
    pole_weight = pole_norm.gather(1, pole_index)
    pole_scale = torch.where(
        cache.adaptive, 1.0e-5, 1.0e-6
    ).to(torch.float64)
    weight_scale = torch.where(
        cache.adaptive, 3.0e-6, 1.0e-7
    ).to(torch.float64)
    deflated = (
        (pole_distance < pole_scale[:, None] * cache.spans[:, None])
        & (pole_weight < weight_scale[:, None] * cache.spans[:, None])
    )
    output = spectral.masked_fill(deflated[:, :, None], 0.0)
    existing = output.gather(2, pole_index[:, :, None])
    replacement = torch.where(
        deflated[:, :, None], torch.ones_like(existing), existing
    )
    output.scatter_(2, pole_index[:, :, None], replacement)
    return output, deflated


@torch.no_grad()
def half_basis_vectors(
    cache: Cache, spectral: torch.Tensor, *, fp32: bool
) -> torch.Tensor:
    unsorted = torch.empty_like(spectral)
    unsorted.scatter_(
        2,
        cache.order[:, None, :].expand(-1, 1024, -1),
        spectral,
    )
    left = unsorted[:, :, :512].transpose(1, 2).contiguous()
    right = unsorted[:, :, 512:].transpose(1, 2).contiguous()
    if fp32:
        top = torch.bmm(cache.q0, left.float())
        bottom = torch.bmm(cache.q1, right.float())
    else:
        top = torch.bmm(cache.q0.double(), left)
        bottom = torch.bmm(cache.q1.double(), right)
    return torch.cat((top, bottom), dim=1).float()


@torch.no_grad()
def polar_four(vectors: torch.Tensor, precision: str) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        identity = torch.eye(1024, device=vectors.device)
        # The first Gram is also E765's initial-orthogonality diagnostic.
        # Reusing it for polar step one removes one redundant n1024 GEMM.
        gram = torch.bmm(vectors.transpose(1, 2), vectors)
        vectors = torch.bmm(vectors, 1.5 * identity - 0.5 * gram)
        for _ in range(3):
            gram = torch.bmm(vectors.transpose(1, 2), vectors)
            vectors = torch.bmm(vectors, 1.5 * identity - 0.5 * gram)
        return vectors
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def rayleigh(cache: Cache, vectors: torch.Tensor, precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        values = (vectors * torch.bmm(cache.truncated, vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, 1024, -1)
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def tail(
    cache: Cache,
    *,
    chunk: int,
    fp32_basis: bool,
    matmul_precision: str,
):
    null_vectors = final_null_vectors(cache, chunk)
    spectral, pole_distance, pole_index = rational_vectors(cache, null_vectors)
    spectral, deflated = deflate_vectors(
        cache, spectral, pole_distance, pole_index
    )
    vectors = half_basis_vectors(cache, spectral, fp32=fp32_basis)
    vectors = polar_four(vectors, matmul_precision)
    vectors, values = rayleigh(cache, vectors, matmul_precision)
    return vectors, values, deflated


@torch.no_grad()
def tail_from_null(
    cache: Cache,
    null_vectors: torch.Tensor,
    *,
    fp32_basis: bool,
    matmul_precision: str,
):
    spectral, pole_distance, pole_index = rational_vectors(cache, null_vectors)
    spectral, deflated = deflate_vectors(
        cache, spectral, pole_distance, pole_index
    )
    vectors = half_basis_vectors(cache, spectral, fp32=fp32_basis)
    vectors = polar_four(vectors, matmul_precision)
    vectors, values = rayleigh(cache, vectors, matmul_precision)
    return vectors, values, deflated


@torch.no_grad()
def exact_check(cache: Cache, output) -> dict:
    band_vectors, band_values = output[:2]
    band_check = check_implementation(
        cache.truncated, (band_vectors, band_values)
    )
    dense_count = cache.dense.shape[0]
    dense_vectors = sub.dense_panel_backtransform(
        band_vectors[:dense_count].contiguous(),
        cache.panels,
        precision="highest",
    )
    native_vectors = band_vectors[dense_count:]
    native_input = cache.exact[cache.native].contiguous()
    dense_values = (
        dense_vectors * torch.bmm(cache.dense, dense_vectors)
    ).sum(dim=1)
    dense_values, dense_order = dense_values.sort(dim=1)
    dense_vectors = dense_vectors.gather(
        2, dense_order[:, None, :].expand(-1, 1024, -1)
    )
    native_values = (
        native_vectors * torch.bmm(native_input, native_vectors)
    ).sum(dim=1)
    native_values, native_order = native_values.sort(dim=1)
    native_vectors = native_vectors.gather(
        2, native_order[:, None, :].expand(-1, 1024, -1)
    )
    exact_vectors = torch.empty_like(cache.exact)
    exact_values = torch.empty(
        (cache.exact.shape[0], 1024), device=cache.exact.device
    )
    exact_vectors[~cache.native] = dense_vectors
    exact_values[~cache.native] = dense_values
    exact_vectors[cache.native] = native_vectors
    exact_values[cache.native] = native_values
    final = check_implementation(cache.exact, (exact_vectors, exact_values))
    return {
        "band31_checker": list(band_check),
        "exact31_checker": list(final),
        "deflated": int(output[2].sum()),
        "passed": bool(band_check[0] and final[0]),
    }


@torch.no_grad()
def main() -> None:
    env_start = environment("start")
    cache, cache_metadata = build_cache()
    emit(
        f"cache roots=38 interval={cache_metadata['root_interval_max']:.3e} "
        f"adaptive={cache_metadata['adaptive_rows']}"
    )

    null_profiles = {}
    null_outputs = {}
    for chunk in NULL_CHUNKS:
        watchdog(f"null_chunk_{chunk}")
        profile = timed(
            lambda chunk=chunk: final_null_vectors(cache, chunk),
            PROFILE_REPEATS,
        )
        null_profiles[str(chunk)] = profile
        null_outputs[chunk] = final_null_vectors(cache, chunk)
        emit(f"null chunk={chunk} median={profile['median_ms']:.4f}ms")
    best_chunk = min(
        NULL_CHUNKS,
        key=lambda chunk: null_profiles[str(chunk)]["median_ms"],
    )
    null_vectors = null_outputs[best_chunk]
    del null_outputs
    spectral, pole_distance, pole_index = rational_vectors(cache, null_vectors)
    deflated_spectral, deflated = deflate_vectors(
        cache, spectral, pole_distance, pole_index
    )
    vectors64 = half_basis_vectors(cache, deflated_spectral, fp32=False)
    vectors32 = half_basis_vectors(cache, deflated_spectral, fp32=True)

    components = {
        "final_null": null_profiles[str(best_chunk)],
        "rational_normalize_and_pole_distance": timed(
            lambda: rational_vectors(cache, null_vectors), PROFILE_REPEATS
        ),
        "deflation": timed(
            lambda: deflate_vectors(
                cache, spectral, pole_distance, pole_index
            ),
            PROFILE_REPEATS,
        ),
        "half_basis_fp64": timed(
            lambda: half_basis_vectors(cache, deflated_spectral, fp32=False),
            PROFILE_REPEATS,
        ),
        "half_basis_fp32": timed(
            lambda: half_basis_vectors(cache, deflated_spectral, fp32=True),
            PROFILE_REPEATS,
        ),
        "polar4_highest_from_fp64_basis": timed(
            lambda: polar_four(vectors64, "highest"), PROFILE_REPEATS
        ),
        "polar4_high_from_fp32_basis": timed(
            lambda: polar_four(vectors32, "high"), PROFILE_REPEATS
        ),
    }
    polar64 = polar_four(vectors64, "highest")
    polar32 = polar_four(vectors32, "high")
    components["rayleigh_highest"] = timed(
        lambda: rayleigh(cache, polar64, "highest"), PROFILE_REPEATS
    )
    components["rayleigh_high"] = timed(
        lambda: rayleigh(cache, polar32, "high"), PROFILE_REPEATS
    )
    for name, row in components.items():
        emit(f"component {name} median={row['median_ms']:.4f}ms")

    variant_specs = {
        "fp64_basis_highest": (False, "highest"),
        "fp32_basis_highest": (True, "highest"),
        "fp32_basis_high": (True, "high"),
    }
    variants = {}
    for name, (fp32_basis, precision) in variant_specs.items():
        watchdog(f"variant_{name}")
        output = tail(
            cache,
            chunk=best_chunk,
            fp32_basis=fp32_basis,
            matmul_precision=precision,
        )
        correctness = exact_check(cache, output)
        timing = timed(
            lambda fp32_basis=fp32_basis, precision=precision: tail(
                cache,
                chunk=best_chunk,
                fp32_basis=fp32_basis,
                matmul_precision=precision,
            ),
            FULL_REPEATS,
        )
        variants[name] = {
            "fp32_half_basis": fp32_basis,
            "polar_and_rayleigh_precision": precision,
            "correctness": correctness,
            "tail_timing": timing,
        }
        emit(
            f"variant {name} pass={correctness['passed']} "
            f"tail={timing['median_ms']:.4f}ms"
        )

    components["secular_block_build"] = timed(
        lambda: secular_blocks(cache, best_chunk), PROFILE_REPEATS
    )
    emit(
        "component secular_block_build "
        f"median={components['secular_block_build']['median_ms']:.4f}ms"
    )
    solver_specs = {
        "lu64_r0_i1": (final_null_lu64, 0.0, 1),
        "lu64_r0_i2": (final_null_lu64, 0.0, 2),
        "lu64_r0_i3": (final_null_lu64, 0.0, 3),
        "lu64_r0_i4": (final_null_lu64, 0.0, 4),
        "lu64_r1e12_i1": (final_null_lu64, 1.0e-12, 1),
        "lu64_r1e10_i1": (final_null_lu64, 1.0e-10, 1),
        "lu64_r1e12_i2": (final_null_lu64, 1.0e-12, 2),
        "schur32_r0_i1": (final_null_schur32, 0.0, 1),
        "schur32_r0_i2": (final_null_schur32, 0.0, 2),
        "schur32_r0_i3": (final_null_schur32, 0.0, 3),
        "schur32_r0_i4": (final_null_schur32, 0.0, 4),
        "schur32_r1e12_i1": (final_null_schur32, 1.0e-12, 1),
        "schur32_r1e10_i1": (final_null_schur32, 1.0e-10, 1),
        "schur32_r1e12_i2": (final_null_schur32, 1.0e-12, 2),
    }
    null_solver_variants = {}
    for name, (solver, ridge, iterations) in solver_specs.items():
        watchdog(f"solver_{name}")
        null_candidate = solver(
            cache,
            best_chunk,
            ridge=ridge,
            iterations=iterations,
        )
        output = tail_from_null(
            cache,
            null_candidate,
            fp32_basis=True,
            matmul_precision="high",
        )
        correctness = exact_check(cache, output)
        null_timing = timed(
            lambda solver=solver, ridge=ridge, iterations=iterations: solver(
                cache,
                best_chunk,
                ridge=ridge,
                iterations=iterations,
            ),
            3,
        )
        full_timing = timed(
            lambda solver=solver, ridge=ridge, iterations=iterations: tail_from_null(
                cache,
                solver(
                    cache,
                    best_chunk,
                    ridge=ridge,
                    iterations=iterations,
                ),
                fp32_basis=True,
                matmul_precision="high",
            ),
            3,
        )
        row = {
            "solver": solver.__name__,
            "ridge": ridge,
            "inverse_iterations": iterations,
            "correctness": correctness,
            "null_timing": null_timing,
            "tail_timing": full_timing,
        }
        null_solver_variants[name] = row
        emit(
            f"null_solver {name} pass={correctness['passed']} "
            f"null={null_timing['median_ms']:.4f}ms "
            f"tail={full_timing['median_ms']:.4f}ms"
        )

    correct = [
        (name, row)
        for name, row in variants.items()
        if row["correctness"]["passed"]
    ]
    correct.extend(
        (f"null_solver:{name}", row)
        for name, row in null_solver_variants.items()
        if row["correctness"]["passed"]
    )
    winning_item = (
        min(correct, key=lambda item: item[1]["tail_timing"]["median_ms"])
        if correct
        else None
    )
    winner = winning_item[0] if winning_item is not None else None
    winner_ms = (
        winning_item[1]["tail_timing"]["median_ms"]
        if winning_item is not None
        else None
    )
    fast_non_null_ms = sum(
        components[name]["median_ms"]
        for name in (
            "rational_normalize_and_pole_distance",
            "deflation",
            "half_basis_fp32",
            "polar4_high_from_fp32_basis",
            "rayleigh_high",
        )
    )
    block_build_ms = components["secular_block_build"]["median_ms"]
    null_budget_for_8ms = 8.0 - fast_non_null_ms
    null_budget_for_5ms = 5.0 - fast_non_null_ms
    result = {
        "experiment": "E776 block-secular post-root merge tail",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "environment_finish": environment("finish"),
        "counts": {
            "exact": int(cache.exact.shape[0]),
            "dense_reduced": int(cache.dense.shape[0]),
            "native_band": int(cache.native.sum()),
        },
        "root_cache": cache_metadata,
        "harness_correction": {
            "earlier_nan_was_algorithmic": False,
            "root_cause": (
                "diagonal/weights are globally pole-sorted, which interleaves "
                "left/right half rows; the first prototype incorrectly sliced "
                "the first/last 512 sorted rows as the two halves"
            ),
            "repair": (
                "gather left/right supports through positions where the global "
                "order is <512 or >=512; keep rational vectors globally sorted"
            ),
            "corrected_fp64_eigh_exact31_passes": bool(
                variants["fp64_basis_highest"]["correctness"]["passed"]
            ),
        },
        "timing_scope": {
            "includes": [
                "final FP64 64x64 secular null vectors",
                "FP64 rational vectors and pole-aware deflation",
                "half-basis multiplication",
                "four FP32 polar steps with first-Gram reuse",
                "FP32 Rayleigh values, sort and gather",
            ],
            "excludes": [
                "38-step root bisection",
                "half solvers",
                "dense-to-band",
                "dense panel backtransform",
            ],
            "default_stream_only": True,
            "secondary_streams": False,
        },
        "null_chunk_profiles": null_profiles,
        "best_null_chunk": best_chunk,
        "components": components,
        "variants": variants,
        "null_solver_variants": null_solver_variants,
        "winner": winner,
        "winner_tail_ms": winner_ms,
        "derived_budget": {
            "fast_non_null_tail_sum_ms": fast_non_null_ms,
            "secular_block_build_ms": block_build_ms,
            "ideal_free_null_algebra_but_current_block_build_tail_ms": (
                fast_non_null_ms + block_build_ms
            ),
            "complete_null_budget_for_8ms_tail_ms": null_budget_for_8ms,
            "complete_null_budget_for_5ms_tail_ms": null_budget_for_5ms,
        },
        "fixed64_cuda_assessment": {
            "worth_independent_continuation": False,
            "reason": (
                "A null eigensolver alone cannot meet the target: the correct "
                "FP64 secular block build already exceeds the entire remaining "
                "null budget. Meeting 8 ms would require a fused Gram+null "
                "kernel below the reported complete-null budget, not merely "
                "replacing torch.linalg.eigh. E770 already measures the 38-step "
                "root phase near 190 ms, so this route is end-to-end closed."
            ),
            "e770_roots38_ms": 190.03829956054688,
        },
        "target_tail_ms": 8.0,
        "ideal_tail_ms": 5.0,
        "decision": (
            "TAIL_LE5"
            if winner_ms is not None and winner_ms <= 5.0
            else "TAIL_LE8"
            if winner_ms is not None and winner_ms <= 8.0
            else "TAIL_ABOVE8"
            if winner_ms is not None
            else "NO_CORRECT_BATCHED_TAIL"
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    emit(
        f"decision={result['decision']} winner={winner} "
        f"tail_ms={winner_ms}"
    )
    write_log()


if __name__ == "__main__":
    main()
