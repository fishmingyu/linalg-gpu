"""Single-default-queue fused sparse-WY producer/consumer for mixed512.

The B32 reduction and sparse-WY replay cannot directly share a kernel because
the tridiagonal eigensolve and adjacent repair form a mandatory global
dependency between them.  This research-only candidate therefore fuses the
nearest legal producer/consumer boundary: compact-WY factor construction and
factor consumption.  Each persistent Q-column program builds the triangular
factor in registers and immediately applies it, eliminating the global factor
tensor and its separate producer launch.  No stream API is used and the
production raw CUDA launcher remains untouched on its null/default queue.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
import statistics
from typing import Any, Callable, Iterator

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770001
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROUTE_NAMES = (
    "lowrank",
    "unknown",
    "spectrum",
    "band",
    "dense",
    "repeated",
    "clustered",
    "psd",
    "rowscale",
)


@triton.jit
def _bw438_fused_band32_sparse_wy_kernel(
    q,
    reflectors,
    block_cols: tl.constexpr,
):
    """Build one factor in registers and consume it on the same Q tile."""
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512

    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (512 - column - 2 + 31) // 32
            active = (column >= 0) & (spatial_block < block_count)
            union_start = high_column - 30 + spatial_block * 32
            reflector_lane = local_row[:, None] - (31 - rank[None, :])
            support = column[None, :] + 1 + spatial_block * 32
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < 32)
                & (support + reflector_lane < 512)
            )
            address = (
                reflectors
                + batch * 512 * 16 * 64
                + (column[None, :] * 16 + spatial_block) * 64
                + reflector_lane
            )
            vectors = tl.load(address, mask=reflector_mask, other=0.0)

            # This is the production factor builder, now local to the
            # consumer program instead of writing/reading a 5-D global tensor.
            gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
            factor_row = rank[:, None]
            factor_col = rank[None, :]
            triangular = tl.where(
                (factor_row == factor_col) & active[:, None], 2.0, 0.0
            ).to(tl.float32)
            for current_column in tl.static_range(1, 32):
                gram_column = tl.sum(
                    tl.where(
                        factor_col == current_column, gram, 0.0
                    ),
                    axis=1,
                )
                overlap = tl.sum(
                    tl.where(
                        factor_col < current_column,
                        triangular * gram_column[None, :],
                        0.0,
                    ),
                    axis=1,
                )
                triangular = tl.where(
                    (factor_col == current_column)
                    & (factor_row < current_column),
                    (-2.0 * overlap)[:, None],
                    triangular,
                )

            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            tile = tl.load(
                q + q_base + rows[:, None] * 512 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            projection = tl.dot(
                tl.trans(vectors), tile, input_precision="tf32x3"
            )
            transformed = tl.dot(
                tl.trans(triangular),
                projection,
                input_precision="tf32x3",
            )
            tile -= tl.dot(
                vectors, transformed, input_precision="tf32x3"
            )
            tl.store(
                q + q_base + rows[:, None] * 512 + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def fused_replay(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    block_cols: int,
    warps: int,
) -> torch.Tensor:
    output = vectors.clone()
    _bw438_fused_band32_sparse_wy_kernel[
        (vectors.shape[0], triton.cdiv(512, block_cols))
    ](
        output,
        reflectors,
        block_cols=block_cols,
        num_warps=warps,
        num_stages=1,
    )
    return output


def elapsed(call: Callable[[], Any]) -> tuple[float, Any]:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def timed(
    call: Callable[[], Any], repeats: int, warmup: int = 2
) -> tuple[dict[str, Any], Any]:
    output = None
    for _ in range(warmup):
        output = call()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        duration, output = elapsed(call)
        samples.append(duration)
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }, output


def paired(
    production: Callable[[], Any],
    candidate: Callable[[], Any],
    pairs: int,
) -> dict[str, Any]:
    for call in (production, candidate, candidate, production):
        output = call()
        del output
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        local = {}
        for label in order:
            duration, output = elapsed(
                production if label == "production" else candidate
            )
            samples[label].append(duration)
            local[label] = duration
            del output
        deltas.append(local["candidate"] - local["production"])
    production_ms = statistics.median(samples["production"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": production_ms / candidate_ms,
        "median_paired_delta_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@contextlib.contextmanager
def replay_policy(config: tuple[int, int] | None) -> Iterator[None]:
    original = sub._e243_band32_sparse_wy_replay
    if config is not None:
        block_cols, warps = config

        def replacement(vectors: torch.Tensor, reflectors: torch.Tensor):
            return fused_replay(vectors, reflectors, block_cols, warps)

        sub._e243_band32_sparse_wy_replay = replacement
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


@torch.no_grad()
def parent_call(data: torch.Tensor, config: tuple[int, int] | None):
    with replay_policy(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def actual_groups(data: torch.Tensor) -> tuple[dict[str, int], torch.Tensor]:
    masks = sub.mixed_profile_masks(data)
    counts = {name: int(masks[name].sum().item()) for name in ROUTE_NAMES}
    return counts, data[masks["band"]].contiguous()


@torch.no_grad()
def prepare_band_leaf(band: torch.Tensor):
    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    vectors = torch.empty_like(band)
    values = torch.empty((band.shape[0], 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (band.shape[0], 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    torch.cuda.synchronize()
    return vectors, values, reflectors


@torch.no_grad()
def evaluate(
    isolated_repeats: int,
    parent_pairs: int,
) -> dict[str, Any]:
    data = generate_input(640, 512, 2, ACTUAL_SEED, "mixed")
    counts, band = actual_groups(data)
    if counts["band"] != 51:
        raise RuntimeError(f"expected actual band51, got {counts['band']}")
    vectors, values, reflectors = prepare_band_leaf(band)

    production_timing, production_output = timed(
        lambda: sub._e243_band32_sparse_wy_replay(
            vectors.clone(), reflectors
        ),
        isolated_repeats,
    )
    production_check = check_implementation(
        band, (production_output, values)
    )

    configs = ((32, 4), (64, 8), (128, 8))
    variants: dict[str, Any] = {}
    correct_configs = []
    for config in configs:
        name = f"cols{config[0]}_warps{config[1]}"
        record: dict[str, Any] = {"config": list(config)}
        try:
            timing, output = timed(
                lambda config=config: fused_replay(
                    vectors.clone(), reflectors, *config
                ),
                isolated_repeats,
            )
            check = check_implementation(band, (output, values))
            record.update(
                {
                    "status": "ok",
                    "timing": timing,
                    "speedup_vs_production_replay": (
                        production_timing["median_ms"]
                        / timing["median_ms"]
                    ),
                    "checker": {
                        "passed": bool(check[0]),
                        "message": check[1],
                    },
                    "max_abs_vs_production": float(
                        (output - production_output).abs().amax()
                    ),
                }
            )
            if check[0]:
                correct_configs.append(config)
        except Exception as error:
            record.update(
                {
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                }
            )
        variants[name] = record

    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "prior_candidate_status": {
            "name": "E433 secondary-stream overlap",
            "valid_under_report_contract": False,
            "reason": "REPORT requires one default queue",
            "integration_forbidden": True,
        },
        "branch_counts": counts,
        "dependency_audit": {
            "order": [
                "B32-to-tridiagonal",
                "tridiagonal eigensolve",
                "adjacent repair",
                "sparse-WY replay",
            ],
            "direct_b32_to_replay_fusion_legal": False,
            "reason": (
                "replay consumes repaired eigenvectors, not the B32 producer "
                "output; crossing the eigensolve requires a monolithic global "
                "synchronization design"
            ),
            "nearest_legal_fusion": "sparse-WY factor build + replay",
        },
        "queue_contract": {
            "single_default_queue_only": True,
            "stream_api_used": False,
            "raw_cuda_null_queue_unchanged": True,
        },
        "production_replay": {
            "timing": production_timing,
            "checker": {
                "passed": bool(production_check[0]),
                "message": production_check[1],
            },
            "global_factor_tensor_bytes": int(51 * 16 * 16 * 32 * 32 * 4),
            "kernel_launches": 2,
        },
        "fused_variants": variants,
        "parent_gate_required_speedup": 1.03,
        "submission_modified": False,
    }

    if not correct_configs:
        result["winner"] = None
        result["parent_ab"] = "skipped: no correct fused variant"
        result["decision"] = "close"
        return result

    winner = min(
        correct_configs,
        key=lambda config: variants[
            f"cols{config[0]}_warps{config[1]}"
        ]["timing"]["median_ms"],
    )
    winner_name = f"cols{winner[0]}_warps{winner[1]}"
    candidate_output = parent_call(data, winner)
    torch.cuda.synchronize()
    candidate_check = check_implementation(data, candidate_output)
    del candidate_output
    parent_ab = paired(
        lambda: parent_call(data, None),
        lambda: parent_call(data, winner),
        parent_pairs,
    )
    promote = bool(candidate_check[0] and parent_ab["speedup"] >= 1.03)
    result.update(
        {
            "winner": winner_name,
            "parent_checker": {
                "passed": bool(candidate_check[0]),
                "message": candidate_check[1],
            },
            "parent_ab": parent_ab,
            "gate": {
                "checker_passed": bool(candidate_check[0]),
                "observed_speedup": parent_ab["speedup"],
                "required_speedup": 1.03,
                "promote": promote,
            },
            "decision": "promote" if promote else "close",
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--isolated-repeats", type=int, default=9)
    parser.add_argument("--parent-pairs", type=int, default=16)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw438_mixed512_singlequeue_fused_wy.json",
    )
    args = parser.parse_args()
    if args.isolated_repeats < 7:
        raise ValueError("BW438 requires at least seven isolated repeats")
    if args.parent_pairs < 16:
        raise ValueError("BW438 requires at least sixteen parent pairs")
    result = evaluate(args.isolated_repeats, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
