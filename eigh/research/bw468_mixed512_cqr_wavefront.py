"""Pool the earliest independent mixed512 spectrum/PSD n256 CQR wave.

The current E484 leaf229 pooling remains intact.  This prototype additionally
splits the spectrum specialist before its first low-range CQR and the PSD
specialist before its top-range CQR.  Both calls have identical parameters,
so their batch52 and batch83 inputs are concatenated for one batch135 call,
then split back before either branch continues in its original order.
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
WAVE_LOG: list[dict[str, int]] = []


@torch.no_grad()
def route_groups(data: torch.Tensor, stats: torch.Tensor):
    batch = data.shape[0]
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
    return counts, starts, order, groups


@torch.no_grad()
def spectrum_first_cqr_input(data: torch.Tensor):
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
        low_input = operator.gather(
            2, low_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        return low_input, (data, eye, operator)
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def spectrum_after_first_cqr(state, low: torch.Tensor):
    data, eye, operator = state
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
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


def psd_first_cqr_input(psd: torch.Tensor, rowscale: torch.Tensor):
    return psd[:, :, :256].contiguous(), (psd, rowscale)


@torch.no_grad()
def psd_after_first_cqr(state, top: torch.Tensor):
    psd, rowscale = state
    bp, n, _ = psd.shape
    br = rowscale.shape[0]
    previous = torch.get_float32_matmul_precision()
    try:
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


def common_cqr(matrix: torch.Tensor):
    return sub._e084_cholesky_orthonormalize256(
        matrix,
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
    )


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


def timing_summary(samples, deltas):
    baseline = statistics.median(samples["separate"])
    candidate = statistics.median(samples["pooled"])
    midpoint = len(deltas) // 2
    return {
        "pairs": len(deltas),
        "separate_median_ms": baseline,
        "pooled_median_ms": candidate,
        "saving_ms": baseline - candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "paired_delta_median_ms": statistics.median(deltas),
        "pooled_faster_pairs": sum(delta < 0 for delta in deltas),
        "first_half_paired_delta_median_ms": statistics.median(
            deltas[:midpoint]
        ),
        "last_half_paired_delta_median_ms": statistics.median(
            deltas[midpoint:]
        ),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def isolated_pairing(spectrum_input, psd_input, pairs: int):
    pooled_input = torch.cat((spectrum_input, psd_input), dim=0)

    def separate():
        return common_cqr(spectrum_input), common_cqr(psd_input)

    def pooled_with_cat():
        return common_cqr(torch.cat((spectrum_input, psd_input), dim=0))

    for call in (separate, pooled_with_cat, pooled_with_cat, separate):
        output = call()
        del output
    torch.cuda.synchronize()
    samples = {"separate": [], "pooled": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("separate", separate), ("pooled", pooled_with_cat))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, call in arms:
            local[name] = elapsed(call)
            samples[name].append(local[name])
        deltas.append(local["pooled"] - local["separate"])
        print("isolated", pair_index, local, flush=True)

    separate_output = separate()
    pooled_output = common_cqr(pooled_input)
    split = spectrum_input.shape[0]
    equivalence = {
        "spectrum_max_abs": float(
            (separate_output[0] - pooled_output[:split]).abs().amax()
        ),
        "psd_max_abs": float(
            (separate_output[1] - pooled_output[split:]).abs().amax()
        ),
        "bit_exact": bool(
            torch.equal(separate_output[0], pooled_output[:split])
            and torch.equal(separate_output[1], pooled_output[split:])
        ),
    }
    return {**timing_summary(samples, deltas), "equivalence": equivalence}


@torch.no_grad()
def wavefront_scheduler(data: torch.Tensor, stats: torch.Tensor):
    batch, n, _ = data.shape
    counts, starts, order, groups = route_groups(data, stats)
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

    spectrum_leaves = None
    spectrum_state = None
    psd_prefix_state = None
    pooled_cqr = False
    if spectrum_input.shape[0]:
        spectrum_seed, spectrum_prefix_state = spectrum_first_cqr_input(
            spectrum_input
        )
    else:
        spectrum_seed = None
        spectrum_prefix_state = None
    if psd_input.shape[0] and rowscale_input.shape[0]:
        psd_seed, psd_prefix_state = psd_first_cqr_input(
            psd_input, rowscale_input
        )
    else:
        psd_seed = None

    if spectrum_seed is not None and psd_seed is not None:
        spectrum_count = spectrum_seed.shape[0]
        pooled_seed = torch.cat((spectrum_seed, psd_seed), dim=0)
        pooled_basis = common_cqr(pooled_seed)
        first_low = pooled_basis[:spectrum_count]
        psd_top = pooled_basis[spectrum_count:]
        pooled_cqr = True
        WAVE_LOG.append(
            {
                "spectrum_cqr": int(spectrum_count),
                "psd_cqr": int(psd_seed.shape[0]),
                "pooled_cqr": int(pooled_seed.shape[0]),
            }
        )
    else:
        first_low = common_cqr(spectrum_seed) if spectrum_seed is not None else None
        psd_top = common_cqr(psd_seed) if psd_seed is not None else None

    if spectrum_seed is not None:
        spectrum_leaves, spectrum_state = spectrum_after_first_cqr(
            spectrum_prefix_state, first_low
        )
        # A real continuation does not retain the consumed sign/projector
        # state.  Explicitly end these Python references before the dense,
        # repeated, and clustered waves below.  When CQR was pooled, detach
        # the PSD half from the batch135 backing allocation; only that batch83
        # result must remain live until the later PSD continuation.
        del spectrum_prefix_state, spectrum_seed, first_low
        if pooled_cqr:
            psd_top = psd_top.clone()
            del pooled_basis, pooled_seed
    if psd_seed is not None:
        del psd_seed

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

    if psd_top is not None:
        psd_leaves, psd_state = psd_after_first_cqr(
            psd_prefix_state, psd_top
        )
    else:
        psd_leaves = None
        psd_state = None

    if spectrum_leaves is not None and psd_leaves is not None:
        spectrum_leaf_count = spectrum_leaves.shape[0]
        pooled_leaves = torch.cat((spectrum_leaves, psd_leaves), dim=0)
        pooled_values, pooled_vectors = sub._e208_dense1024_leaf_eigh(
            pooled_leaves
        )
        spectrum_output = sub._e484_mixed_spectrum_post(
            spectrum_state,
            pooled_values[:spectrum_leaf_count],
            pooled_vectors[:spectrum_leaf_count],
        )
        psd_output, rowscale_output = sub._e484_mixed_psd_rowscale_post(
            psd_state,
            pooled_values[spectrum_leaf_count:],
            pooled_vectors[spectrum_leaf_count:],
        )
        if pooled_cqr:
            WAVE_LOG[-1].update(
                {
                    "spectrum_leaf": int(spectrum_leaf_count),
                    "psd_rowscale_leaf": int(psd_leaves.shape[0]),
                    "pooled_leaf": int(pooled_leaves.shape[0]),
                }
            )
    else:
        if spectrum_leaves is not None:
            leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(
                spectrum_leaves
            )
            spectrum_output = sub._e484_mixed_spectrum_post(
                spectrum_state, leaf_values, leaf_vectors
            )
        else:
            spectrum_output = (spectrum_input, data.new_empty((0, n)))
        if psd_leaves is not None:
            leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(
                psd_leaves
            )
            psd_output, rowscale_output = sub._e484_mixed_psd_rowscale_post(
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
    sub._mixed512_eigh_scheduled = wavefront_scheduler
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


@torch.no_grad()
def parent_pairs(data, pairs: int):
    for _ in range(3):
        parent(data, False)
        parent(data, True)
    torch.cuda.synchronize()
    samples = {"production_e484": [], "wavefront": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production_e484", False), ("wavefront", True))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        deltas.append(local["wavefront"] - local["production_e484"])
        print("parent", pair_index, local, flush=True)
    baseline = statistics.median(samples["production_e484"])
    candidate = statistics.median(samples["wavefront"])
    return {
        "pairs": pairs,
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "saving_ms": baseline - candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def equivalence(data):
    WAVE_LOG.clear()
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bit_exact": bool(torch.equal(production[0], candidate[0])),
        "values_bit_exact": bool(torch.equal(production[1], candidate[1])),
        "production_checker": check_implementation(data, production),
        "candidate_checker": check_implementation(data, candidate),
        "waves": list(WAVE_LOG),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated-pairs", type=int, default=32)
    parser.add_argument("--parent-pairs", type=int, default=40)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw468_mixed512_cqr_wavefront.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    _, stats = sub._e154_fused_n512_route(actual)
    counts, _, _, groups = route_groups(actual, stats)
    spectrum_input, _ = spectrum_first_cqr_input(groups[2])
    psd_input, _ = psd_first_cqr_input(groups[7], groups[8])
    isolated = isolated_pairing(
        spectrum_input, psd_input, args.isolated_pairs
    )
    stable_isolated = (
        isolated["paired_delta_median_ms"] <= -0.15
        and isolated["first_half_paired_delta_median_ms"] <= -0.15
        and isolated["last_half_paired_delta_median_ms"] <= -0.15
        and isolated["pooled_faster_pairs"] >= 0.75 * args.isolated_pairs
        and isolated["equivalence"]["bit_exact"]
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "route_counts": counts,
        "cqr_shapes": [list(spectrum_input.shape), list(psd_input.shape)],
        "isolated": isolated,
        "isolated_gate_ge_0p15_ms": stable_isolated,
        "second_legal_cross_branch_stage": (
            "none: PSD has no second _e084 CQR; its next stage is mixed_qr_active"
        ),
        "parent": None,
        "actual_equivalence": None,
        "rotations": [],
        "submission_modified": False,
    }
    if stable_isolated:
        result["actual_equivalence"] = equivalence(actual)
        result["parent"] = parent_pairs(actual, args.parent_pairs)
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
        all_correct = result["actual_equivalence"]["candidate_checker"][0] and all(
            row["candidate_checker"][0] for row in result["rotations"]
        )
        result["decision"] = (
            "promote for integration audit"
            if all_correct
            and result["parent"]["paired_delta_median_ms"] < 0.0
            and result["parent"]["candidate_faster_pairs"] >= 0.75 * args.parent_pairs
            else "close: isolated saving did not survive real parent"
        )
    else:
        result["decision"] = "close: isolated pooled CQR failed stable 0.15 ms gate"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "isolated": result["isolated"],
        "parent": result["parent"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
