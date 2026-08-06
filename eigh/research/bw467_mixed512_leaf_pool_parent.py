"""Real mixed512 parent prototype for pooling spectrum and PSD leaves.

The production spectrum and PSD/rowscale specialists are split immediately
around their `_e208_dense1024_leaf_eigh` calls.  Their n256 leaves are solved
as one batch, split back at the original boundary, and passed through exact
copies of the production continuations.  All work stays on the default CUDA
queue and this module never edits ``submission.py``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
PRODUCTION_SCHEDULER = sub._mixed512_eigh_scheduled
POOL_LOG: list[dict[str, int]] = []


@torch.no_grad()
def spectrum_pre(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        ratio = 10.0 ** (2.0 / 511.0)
        energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
        scale = data.square().sum(dim=(-2, -1)).sqrt() / (energy**0.5)
        sign = (data / (1.2 * scale[:, None, None])).to(torch.float16)
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = 0.5 * (eye - sign.to(torch.float32))
        operator = projector @ projector
        operator = operator @ operator

        low_indices = operator.diagonal(dim1=-2, dim2=-1).topk(
            rank, dim=-1
        ).indices
        low = operator.gather(
            2, low_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )

        high_operator = eye - operator
        high_indices = high_operator.diagonal(dim1=-2, dim2=-1).topk(
            rank, dim=-1
        ).indices
        high = high_operator.gather(
            2, high_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        high = sub._e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
        high -= low @ (low.mT @ high)
        torch.set_float32_matmul_precision("high")
        high = sub._e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        high = high_operator @ high
        high -= low @ (low.mT @ high)
        high = sub.normalize_columns_(high)

        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ data @ basis
        leaves = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()
        return leaves, (data, low, high)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def spectrum_post(state, leaf_values, leaf_vectors):
    data, low, high = state
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = torch.cat(
            (
                low @ leaf_vectors[:batch],
                high @ leaf_vectors[batch:],
            ),
            dim=-1,
        )
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def psd_rowscale_pre(psd: torch.Tensor, rowscale: torch.Tensor):
    bp, n, _ = psd.shape
    br = rowscale.shape[0]
    previous = torch.get_float32_matmul_precision()
    try:
        top = sub._e084_cholesky_orthonormalize256(
            psd[:, :, :256].contiguous(),
            passes=1,
            ridge=1.0e-6,
            final_ridge=1.0e-8,
        )
        full = sub.mixed_qr_active(
            (psd @ top).contiguous(), complete=True, module=None
        )
        torch.set_float32_matmul_precision("highest")
        gram = full.mT @ full
        full = torch.baddbmm(full, full, gram, beta=1.5, alpha=-0.5)
        top, tail = full[:, :, :256], full[:, :, 256:]
        projected = top.mT @ psd @ top
        row_projected = rowscale[:, :256, :256].contiguous()
        leaves = torch.cat((projected, row_projected), dim=0)
        return leaves, (psd, rowscale, top, tail, bp, br, n)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def psd_rowscale_post(state, leaf_values, leaf_vectors):
    psd, rowscale, top, tail, bp, br, n = state
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        psd_vectors = torch.cat((tail, top @ leaf_vectors[:bp]), dim=-1)
        psd_values = torch.cat(
            (
                torch.zeros((bp, 256), device=psd.device),
                leaf_values[:bp],
            ),
            dim=-1,
        )
        row_vectors = torch.eye(n, device=psd.device).expand(
            br, -1, -1
        ).clone()
        row_vectors[:, :256, :256] = leaf_vectors[bp:]
        row_values = torch.cat(
            (
                leaf_values[bp:],
                torch.zeros((br, 256), device=psd.device),
            ),
            dim=-1,
        )
        row_values, order = row_values.sort(dim=-1)
        row_vectors = row_vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        return (psd_vectors, psd_values), (row_vectors, row_values)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def pooled_scheduler(data: torch.Tensor, stats: torch.Tensor):
    """Production scheduler with only the two leaf waves pooled."""
    batch, n, _ = data.shape
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i] : starts[i + 1]] for i in range(9)]
    (
        lowrank_input,
        unknown_input,
        spectrum_input,
        band_input,
        dense_input,
        repeated_input,
        clustered_input,
        psd_input,
        rowscale_input,
    ) = groups

    previous_precision = torch.get_float32_matmul_precision()
    dense_exact_output, band_output = sub._mixed512_owned_exact_packed(
        unknown_input, band_input, counts[1]
    )
    lowrank_output = (
        sub._e212_mixed_lowrank512(lowrank_input)
        if lowrank_input.shape[0]
        else (lowrank_input, data.new_empty((0, n)))
    )
    if spectrum_input.shape[0]:
        spectrum_leaves, spectrum_state = spectrum_pre(spectrum_input)
    else:
        spectrum_leaves = None
        spectrum_state = None
    dense_output = (
        sub.mixed_dense_fast(dense_input, hybrid_solver=sub.hybrid_eigh_512)
        if dense_input.shape[0]
        else (dense_input, data.new_empty((0, n)))
    )
    torch.set_float32_matmul_precision(previous_precision)
    repeated_output = (
        sub.mixed_repeated_krylov_eigh(repeated_input, seed_width=76)
        if repeated_input.shape[0]
        else (repeated_input, data.new_empty((0, n)))
    )
    clustered_output = (
        sub._clustered512_eigh_qr(clustered_input)
        if clustered_input.shape[0]
        else (clustered_input, data.new_empty((0, n)))
    )

    psd_state = None
    psd_leaves = None
    if psd_input.shape[0] and rowscale_input.shape[0]:
        psd_leaves, psd_state = psd_rowscale_pre(
            psd_input, rowscale_input
        )

    if spectrum_leaves is not None and psd_leaves is not None:
        spectrum_leaf_count = spectrum_leaves.shape[0]
        psd_leaf_count = psd_leaves.shape[0]
        pooled = torch.cat((spectrum_leaves, psd_leaves), dim=0)
        pooled_values, pooled_vectors = sub._e208_dense1024_leaf_eigh(pooled)
        spectrum_output = spectrum_post(
            spectrum_state,
            pooled_values[:spectrum_leaf_count],
            pooled_vectors[:spectrum_leaf_count],
        )
        psd_output, rowscale_output = psd_rowscale_post(
            psd_state,
            pooled_values[spectrum_leaf_count:],
            pooled_vectors[spectrum_leaf_count:],
        )
        POOL_LOG.append(
            {
                "spectrum": int(spectrum_leaf_count),
                "psd_rowscale": int(psd_leaf_count),
                "pooled": int(pooled.shape[0]),
            }
        )
    else:
        if spectrum_leaves is not None:
            leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(
                spectrum_leaves
            )
            spectrum_output = spectrum_post(
                spectrum_state, leaf_values, leaf_vectors
            )
        else:
            spectrum_output = (spectrum_input, data.new_empty((0, n)))

        if psd_leaves is not None:
            leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(
                psd_leaves
            )
            psd_output, rowscale_output = psd_rowscale_post(
                psd_state, leaf_values, leaf_vectors
            )
        else:
            remaining = torch.cat((psd_input, rowscale_input), dim=0)
            if remaining.shape[0]:
                remaining_values, remaining_vectors = torch.linalg.eigh(
                    remaining
                )
                split = psd_input.shape[0]
                psd_output = (
                    remaining_vectors[:split], remaining_values[:split]
                )
                rowscale_output = (
                    remaining_vectors[split:], remaining_values[split:]
                )
            else:
                empty_values = data.new_empty((0, n))
                psd_output = (psd_input, empty_values)
                rowscale_output = (rowscale_input, empty_values)

    if psd_input.shape[0] and rowscale_input.shape[0]:
        rowscale_output = sub._mixed512_rowscale_input_guard(
            rowscale_input, rowscale_output[0], rowscale_output[1]
        )

    vectors = torch.empty_like(data)
    values = torch.empty((batch, n), device=data.device, dtype=data.dtype)
    routed_outputs = (
        (0, starts[1], lowrank_output),
        (starts[1], starts[2], dense_exact_output),
        (starts[2], starts[3], spectrum_output),
        (starts[3], starts[4], band_output),
        (starts[4], starts[5], dense_output),
        (starts[5], starts[6], repeated_output),
        (starts[6], starts[7], clustered_output),
        (starts[7], starts[8], psd_output),
        (starts[8], starts[9], rowscale_output),
    )
    for begin, end, output in routed_outputs:
        destination = order[begin:end]
        vectors[destination] = output[0]
        values[destination] = output[1]
    return vectors, values


@contextmanager
def candidate_patch():
    sub._mixed512_eigh_scheduled = pooled_scheduler
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = PRODUCTION_SCHEDULER


@torch.no_grad()
def parent(data, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with candidate_patch():
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def paired(data, pairs: int):
    for _ in range(3):
        parent(data, False)
        parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "pooled": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", False), ("pooled", True))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        deltas.append(local["pooled"] - local["production"])
        print(pair_index, local, flush=True)
    production = statistics.median(samples["production"])
    pooled = statistics.median(samples["pooled"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "pooled_median_ms": pooled,
        "improvement_fraction": 1.0 - pooled / production,
        "saving_ms": production - pooled,
        "paired_delta_median_ms": statistics.median(deltas),
        "pooled_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def equivalence(data):
    POOL_LOG.clear()
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    differences = {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bit_exact": bool(torch.equal(production[0], candidate[0])),
        "values_bit_exact": bool(torch.equal(production[1], candidate[1])),
    }
    result = {
        "equivalence": differences,
        "production_checker": check_implementation(data, production),
        "candidate_checker": check_implementation(data, candidate),
        "pool_waves": list(POOL_LOG),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw467_mixed512_leaf_pool_parent.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "actual_equivalence": equivalence(actual),
        "actual_parent_timing": paired(actual, args.pairs),
        "rotations": [],
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        combined_seed = _combine(DECLARED_SEED, global_seed)
        data = generate_input(640, 512, 2, combined_seed, "mixed")
        row = {
            "global_seed": global_seed,
            "combined_seed": combined_seed,
            **equivalence(data),
        }
        result["rotations"].append(row)
        print("rotation", global_seed, row, flush=True)
        del data
    timing = result["actual_parent_timing"]
    all_correct = result["actual_equivalence"]["candidate_checker"][0] and all(
        row["candidate_checker"][0] for row in result["rotations"]
    )
    result["decision"] = (
        "promote for integration audit"
        if all_correct
        and timing["paired_delta_median_ms"] <= -0.1
        and timing["pooled_faster_pairs"] >= 0.75 * args.pairs
        else "close: pooling overhead consumed isolated leaf saving"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "actual_equivalence": result["actual_equivalence"],
        "actual_parent_timing": result["actual_parent_timing"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
