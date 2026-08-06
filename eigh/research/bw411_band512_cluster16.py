"""Blackwell-only n512 B32 cluster16 direct-owner evaluation.

The production cluster8 kernel splits a CTA into two eight-warp subgroups for
early columns.  These cluster16 variants instead start from the unpaired E184
source, assigning at most one band block directly to every cluster rank.  The
non-portable cluster-size opt-in remains local to this research module.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import statistics
from pathlib import Path
from typing import Callable, Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
CLUSTER = 16
THREADS = 512


def cluster16_source(name: str, *, active_chain: bool) -> str:
    source = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(16, 1, 1)")
        .replace(
            "const int batch = blockIdx.x >> 1;",
            "const int batch = blockIdx.x >> 4;",
        )
        .replace("block += 2", "block += 16")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    direct_loop = "for (int block = rank; block < block_count; block += 16)"
    if direct_loop not in source:
        raise RuntimeError("cluster16 direct-owner loop was not generated")
    # Unlike E230, no paired/subgroup control flow may survive this source.
    for forbidden in ("block_wave", "subgroup", "local_warp", "paired"):
        if forbidden in source:
            raise RuntimeError(f"unexpected cluster8 paired token: {forbidden}")

    # E184's source transformation only guards the first reflector write;
    # later chain vectors are redundantly written by every rank.  With 16
    # ranks, degenerate zero-norm tails can otherwise leave a scheduling-
    # dependent reflector even when the reduced tridiagonal is identical.
    chain_write = (
        "                reflectors[destination + i0] = x0;\n"
        "                reflectors[destination + i1] = x1;"
    )
    guarded_chain_write = (
        "                if (rank == 0) {\n"
        "                    reflectors[destination + i0] = x0;\n"
        "                    reflectors[destination + i1] = x1;\n"
        "                }"
    )
    if source.count(chain_write) != 1:
        raise RuntimeError("reflector-chain write marker changed")
    source = source.replace(chain_write, guarded_chain_write, 1)

    if active_chain:
        marker = "        const int first_support = output_column + 1;"
        addition = (
            marker
            + "\n"
            + "        // Rank zero emits all reflectors.  Other active ranks only\n"
            + "        // reconstruct the prefix needed by their directly owned block.\n"
            + "        const int local_block_count = rank == 0 ? block_count\n"
            + "            : (rank < block_count ? min(block_count, rank + 2) : 0);"
        )
        if source.count(marker) != 1:
            raise RuntimeError("first_support marker changed")
        source = source.replace(marker, addition, 1)
        first_vector = "        if (warp == 0) {"
        if source.count(first_vector) < 1:
            raise RuntimeError("v0 marker changed")
        source = source.replace(
            first_vector,
            "        if (local_block_count > 0 && warp == 0) {",
            1,
        )
        chain = "for (int block = 1; block < block_count; ++block)"
        if source.count(chain) != 1:
            raise RuntimeError("reflector-chain loop changed")
        source = source.replace(
            chain,
            "for (int block = 1; block < local_block_count; ++block)",
            1,
        )
    return source


@functools.cache
def kernel(active_chain: bool):
    suffix = "active_chain" if active_chain else "direct"
    name = f"bw411_band32_n512_cluster16_{suffix}"
    result = sub.CUDAKernel(
        sub._fast_nvrtc_compile(
            cluster16_source(name, active_chain=active_chain), name
        ),
        name,
    )
    # CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED.
    result.set_attribute(14, 1)
    return result


@torch.no_grad()
def reduce_cluster16(matrix: torch.Tensor, *, active_chain: bool):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel(active_chain).launch(
        (matrix.shape[0] * CLUSTER, 1, 1),
        (THREADS, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def active_reflector_vectors() -> torch.Tensor:
    active = torch.zeros((512, 16), device="cuda", dtype=torch.bool)
    for column in range(510):
        block_count = (512 - column - 2 + 31) // 32
        active[column, :block_count] = True
    return active


@torch.no_grad()
def numerical_comparison(reference, candidate, active) -> dict[str, object]:
    reference_tri, reference_reflectors = reference
    candidate_tri, candidate_reflectors = candidate
    tri_difference = (candidate_tri - reference_tri).abs()
    reference_vectors = reference_reflectors[..., :32]
    candidate_vectors = candidate_reflectors[..., :32]
    signs = torch.where(
        (reference_vectors * candidate_vectors).sum(dim=-1) < 0.0,
        -1.0,
        1.0,
    )
    reflector_difference = (
        candidate_vectors * signs[..., None] - reference_vectors
    ).abs()[:, active]
    return {
        "tri_exact": bool(torch.equal(reference_tri, candidate_tri)),
        "tri_max_abs": float(tri_difference.max().item()),
        "tri_mean_abs": float(tri_difference.mean().item()),
        "reflector_sign_aligned_max_abs": float(
            reflector_difference.max().item()
        ),
        "reflector_sign_aligned_mean_abs": float(
            reflector_difference.mean().item()
        ),
        "finite": bool(
            torch.isfinite(candidate_tri).all().item()
            and torch.isfinite(candidate_vectors[:, active]).all().item()
        ),
    }


def elapsed(call: Callable[[], object]) -> tuple[float, object]:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired_benchmark(
    baseline: Callable[[], object],
    candidate: Callable[[], object],
    pairs: int,
) -> dict[str, object]:
    baseline()
    candidate()
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        for label in order:
            duration, _ = elapsed(
                baseline if label == "production" else candidate
            )
            samples[label].append(duration)
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_delta = [
        candidate_time - production_time
        for production_time, candidate_time in zip(
            samples["production"], samples["candidate"]
        )
    ]
    return {
        "samples_ms": samples,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_delta_ms": candidate_median - production_median,
        "median_paired_delta_ms": statistics.median(paired_delta),
        "speedup": production_median / candidate_median,
    }


@contextlib.contextmanager
def patched_reduction(reduction) -> Iterator[None]:
    original = sub._e214_band32_to_tridiagonal_n512
    sub._e214_band32_to_tridiagonal_n512 = reduction
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original


@torch.no_grad()
def parent_call(matrix: torch.Tensor, reduction=None):
    if reduction is None:
        return sub.custom_kernel(matrix)
    with patched_reduction(reduction):
        return sub.custom_kernel(matrix)


def parent_correctness(
    mixed: torch.Tensor,
    dense2048: torch.Tensor,
    reduction,
) -> dict[str, object]:
    result = {}
    for label, matrix in (("mixed512", mixed), ("dense2048", dense2048)):
        try:
            output = parent_call(matrix, reduction)
            good, message = check_implementation(matrix, output)
            result[label] = {"correct": good, "checker": message}
        except Exception as error:
            result[label] = {
                "correct": False,
                "error": f"{type(error).__name__}: {error}",
            }
    return result


def launch_geometry(batch: int) -> dict[str, object]:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    clusters = batch
    sms = properties.multi_processor_count
    one_cta_per_sm_clusters = max(1, sms // CLUSTER)
    return {
        "batch": batch,
        "cluster_size": CLUSTER,
        "grid_ctas": batch * CLUSTER,
        "threads_per_cta": THREADS,
        "sms": sms,
        "clusters_if_one_cta_per_sm": one_cta_per_sm_clusters,
        "waves_if_one_cta_per_sm": math.ceil(clusters / one_cta_per_sm_clusters),
        "nonportable_cluster_attribute": 14,
        "nonportable_cluster_value": 1,
    }


def evaluate(pairs: int, parent_pairs: int) -> dict[str, object]:
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = mixed[sub.mixed_profile_masks(mixed)["band"]].contiguous()
    if band.shape[0] != 51:
        raise RuntimeError(f"expected mixed band51, got {band.shape[0]}")
    dense2048 = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "actual_mixed_seed": benchmark_input_seed(770001),
        "launch_geometry": {
            "band51": launch_geometry(51),
            "dense2048_leaves32": launch_geometry(32),
        },
        "variants": {},
    }

    production_output = sub._e214_band32_to_tridiagonal_n512(band)
    active = active_reflector_vectors()
    valid = []
    reductions = {
        "direct": lambda matrix: reduce_cluster16(
            matrix, active_chain=False
        ),
        "active_chain": lambda matrix: reduce_cluster16(
            matrix, active_chain=True
        ),
    }
    for name, reduction in reductions.items():
        record: dict[str, object] = {}
        try:
            candidate_output = reduction(band)
            torch.cuda.synchronize()
            record["launch"] = "success"
            record["numerical"] = numerical_comparison(
                production_output, candidate_output, active
            )
            numerical = record["numerical"]
            if bool(numerical["finite"]) and float(
                numerical["tri_max_abs"]
            ) <= 1.0e-5:
                record["parent_correctness"] = parent_correctness(
                    mixed, dense2048, reduction
                )
                if all(
                    bool(row.get("correct", False))
                    for row in record["parent_correctness"].values()
                ):
                    valid.append(name)
            else:
                record["parent_correctness"] = "skipped: numerical mismatch"
        except Exception as error:
            record["launch"] = "failure"
            record["error"] = f"{type(error).__name__}: {error}"
        result["variants"][name] = record
        print(name, record, flush=True)

    for name in valid:
        reduction = reductions[name]
        timing = paired_benchmark(
            lambda: sub._e214_band32_to_tridiagonal_n512(band),
            lambda reduction=reduction: reduction(band),
            pairs,
        )
        result["variants"][name]["isolated"] = timing
        print(name, "isolated", timing, flush=True)

    promoted = [
        name
        for name in valid
        if float(result["variants"][name]["isolated"]["speedup"]) >= 1.05
    ]
    result["promotion_threshold"] = 1.05
    result["promoted"] = promoted
    if not promoted:
        result["decision"] = "kill: no correct cluster16 variant reached 5%"
        return result

    winner = max(
        promoted,
        key=lambda name: float(
            result["variants"][name]["isolated"]["speedup"]
        ),
    )
    reduction = reductions[winner]
    result["winner"] = winner
    result["parents"] = {
        "mixed512": paired_benchmark(
            lambda: parent_call(mixed),
            lambda: parent_call(mixed, reduction),
            parent_pairs,
        ),
        "dense2048": paired_benchmark(
            lambda: parent_call(dense2048),
            lambda: parent_call(dense2048, reduction),
            parent_pairs,
        ),
    }
    result["decision"] = "promoted to parent A/B"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--parent-pairs", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw411_band512_cluster16.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
