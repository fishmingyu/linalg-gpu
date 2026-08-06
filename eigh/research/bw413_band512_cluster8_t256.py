"""Blackwell occupancy balance for direct-owner n512 B32 chase.

The candidates use the unpaired E184 cluster source with eight-warp CTAs.
Each CTA updates one band block at a time; early columns process subsequent
blocks serially instead of retaining production's two simultaneous subgroups.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research import bw411_band512_cluster16 as common
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
THREADS = 256


def candidate_source(name: str, cluster: int) -> str:
    if cluster not in (4, 8):
        raise ValueError("BW413 supports cluster4 or cluster8")
    shift = {4: 2, 8: 3}[cluster]
    source = (
        sub._e184_n512_cluster2_source()
        .replace(
            "__cluster_dims__(2, 1, 1)",
            f"__cluster_dims__({cluster}, 1, 1)",
        )
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x >> {shift};",
        )
        .replace("block += 2", f"block += {cluster}")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    expected = (
        f"for (int block = rank; block < block_count; block += {cluster})"
    )
    if expected not in source:
        raise RuntimeError("direct-owner loop was not generated")
    for forbidden in ("block_wave", "subgroup", "local_warp", "paired"):
        if forbidden in source:
            raise RuntimeError(f"unexpected production paired token: {forbidden}")

    # Avoid the benign-but-nondeterministic global race inherited from E184:
    # rank zero is the sole owner of every emitted reflector vector.
    chain_write = (
        "                reflectors[destination + i0] = x0;\n"
        "                reflectors[destination + i1] = x1;"
    )
    guarded = (
        "                if (rank == 0) {\n"
        "                    reflectors[destination + i0] = x0;\n"
        "                    reflectors[destination + i1] = x1;\n"
        "                }"
    )
    if source.count(chain_write) != 1:
        raise RuntimeError("reflector-chain write marker changed")
    return source.replace(chain_write, guarded, 1)


@functools.cache
def kernel(cluster: int):
    name = f"bw413_band32_n512_cluster{cluster}_t256"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(name, cluster), name), name
    )


@torch.no_grad()
def reduce_candidate(matrix: torch.Tensor, cluster: int):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel(cluster).launch(
        (matrix.shape[0] * cluster, 1, 1),
        (THREADS, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def geometry(batch: int, cluster: int) -> dict[str, object]:
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    sms = properties.multi_processor_count
    thread_limited_ctas = properties.max_threads_per_multi_processor // THREADS
    thread_limited_clusters = max(1, sms * thread_limited_ctas // cluster)
    return {
        "batch": batch,
        "cluster_size": cluster,
        "grid_ctas": batch * cluster,
        "threads_per_cta": THREADS,
        "warps_per_cta": THREADS // 32,
        "sm_count": sms,
        "max_threads_per_sm": properties.max_threads_per_multi_processor,
        "thread_limited_ctas_per_sm": thread_limited_ctas,
        "thread_limited_concurrent_clusters_upper_bound": thread_limited_clusters,
        "thread_limited_waves_upper_bound_model": math.ceil(
            batch / thread_limited_clusters
        ),
    }


def evaluate(pairs: int, parent_pairs: int) -> dict[str, object]:
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = mixed[sub.mixed_profile_masks(mixed)["band"]].contiguous()
    if band.shape[0] != 51:
        raise RuntimeError(f"expected band51, got {band.shape[0]}")
    dense2048 = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    reference = sub._e214_band32_to_tridiagonal_n512(band)
    active = common.active_reflector_vectors()
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "actual_mixed_seed": benchmark_input_seed(770001),
        "production": {
            "cluster_size": 8,
            "threads_per_cta": 512,
            "paired_subgroups": True,
        },
        "variants": {},
        "promotion_threshold": 1.03,
    }
    reductions = {
        f"cluster{cluster}_t256": (
            lambda matrix, c=cluster: reduce_candidate(matrix, c)
        )
        for cluster in (8, 4)
    }
    valid = []
    for name, reduction in reductions.items():
        cluster = 8 if name.startswith("cluster8") else 4
        record: dict[str, object] = {
            "geometry_band51": geometry(51, cluster),
            "geometry_dense2048_leaves32": geometry(32, cluster),
        }
        try:
            candidate = reduction(band)
            torch.cuda.synchronize()
            record["launch"] = "success"
            record["numerical"] = common.numerical_comparison(
                reference, candidate, active
            )
            numerical = record["numerical"]
            if (
                bool(numerical["finite"])
                and bool(numerical["tri_exact"])
                and float(numerical["reflector_sign_aligned_max_abs"]) == 0.0
            ):
                record["parent_correctness"] = common.parent_correctness(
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
        timing = common.paired_benchmark(
            lambda: sub._e214_band32_to_tridiagonal_n512(band),
            lambda reduction=reduction: reduction(band),
            pairs,
        )
        result["variants"][name]["isolated"] = timing
        print(name, "isolated", timing, flush=True)

    promoted = [
        name
        for name in valid
        if float(result["variants"][name]["isolated"]["speedup"]) >= 1.03
    ]
    result["promoted"] = promoted
    if not promoted:
        result["decision"] = "kill: no correct t256 variant reached 3%"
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
        "mixed512": common.paired_benchmark(
            lambda: common.parent_call(mixed),
            lambda: common.parent_call(mixed, reduction),
            parent_pairs,
        ),
        "dense2048": common.paired_benchmark(
            lambda: common.parent_call(dense2048),
            lambda: common.parent_call(dense2048, reduction),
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
        default=ROOT / "results" / "bw413_band512_cluster8_t256.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
