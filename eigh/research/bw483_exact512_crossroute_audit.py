"""Cross-route exact512 audit and one bounded mixed512 common-wave test.

E609 already measured the generic exact512 core on homogeneous rankdef and
LAPACK batches.  This script records the remaining route domains and tests the
only plausible whole-batch reuse: reduce mixed512's lowrank86 rows to B32 and
run them in one common exact wave with the native-band51 rows.  The production
file is never modified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = (
    "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
)
MIN_PARENT_SAVING_MS = 0.245


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


@torch.no_grad()
def groups_for(data: torch.Tensor):
    _, stats = sub._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = torch.empty(
        (batch,), device=data.device, dtype=torch.int32
    )
    counts_device = torch.zeros(
        (9,), device=data.device, dtype=torch.int32
    )
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=sub.triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    return [packed[starts[i] : starts[i + 1]] for i in range(9)], counts


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def production_pair(lowrank: torch.Tensor, band: torch.Tensor):
    lowrank_output = sub._e212_mixed_lowrank512(lowrank)
    band_output = sub._mixed512_owned_exact_packed(
        band[:0], band, 0
    )[1]
    return lowrank_output, band_output


@torch.no_grad()
def common_exact(lowrank: torch.Tensor, band: torch.Tensor):
    return sub._mixed512_owned_exact_packed(
        lowrank, band, lowrank.shape[0]
    )


@torch.no_grad()
def paired_stage(lowrank: torch.Tensor, band: torch.Tensor, pairs=16):
    functions = {
        "production": lambda: production_pair(lowrank, band),
        "candidate": lambda: common_exact(lowrank, band),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair_index in range(pairs):
        order = (
            ("production", "candidate")
            if pair_index % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            local[name] = timed_once(functions[name])
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"stage pair={pair_index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA stream")

    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    groups, counts = groups_for(data)
    lowrank = groups[0]
    band = groups[3]
    if (lowrank.shape[0], band.shape[0]) != (86, 51):
        raise RuntimeError(
            f"unexpected actual groups: {lowrank.shape[0]}, {band.shape[0]}"
        )

    production_output = production_pair(lowrank, band)
    candidate_output = common_exact(lowrank, band)
    raw_checks = {
        "production_lowrank": check_implementation(
            lowrank, production_output[0]
        ),
        "production_band": check_implementation(
            band, production_output[1]
        ),
        "candidate_lowrank": check_implementation(
            lowrank, candidate_output[0]
        ),
        "candidate_band": check_implementation(
            band, candidate_output[1]
        ),
    }
    print("RAW_CHECKS", json.dumps(raw_checks, indent=2), flush=True)

    lowrank_samples = [
        timed_once(lambda: sub._e212_mixed_lowrank512(lowrank))
        for _ in range(7)
    ]
    band_samples = [
        timed_once(
            lambda: sub._mixed512_owned_exact_packed(
                band[:0], band, 0
            )[1]
        )
        for _ in range(7)
    ]
    stage_timing = paired_stage(lowrank, band)

    historical = {
        "rankdef512": {
            "batch": 640,
            "specialist_parent_ms": 30.95356845855713,
            "generic_exact512_ms": 126.26387405395508,
            "generic_correct": True,
            "source": "results/e609_exact512_crossroute_screen.txt",
        },
        "lapack_even512": {
            "batch": 640,
            "specialist_parent_ms": 30.355392456054688,
            "generic_exact512_ms": 127.14648056030273,
            "generic_correct": True,
            "source": "results/e609_exact512_crossroute_screen.txt",
        },
        "dense2048_leaf": {
            "parent_batch": 8,
            "n512_leaf_batch": 32,
            "former_generic_exact_leaf_ms": 14.921,
            "recursive_n256_leaf_screen_ms": 6.812896,
            "generic_exact_domain": "spectral-quartile dense leaves; parent Newton absorbs leaf similarity error",
            "source": [
                "results/e493_dense2048_phase.txt",
                "results/e494_dense2048_recursive512_leaf.txt"
            ]
        }
    }
    require_hash("finish")
    result = {
        "experiment": "BW483_exact512_crossroute_audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "physical_index": 2,
            "logical_index": device,
            "default_stream_verified": True,
        },
        "mixed_route_counts": {
            name: count
            for name, count in zip(
                (
                    "lowrank",
                    "unknown",
                    "spectrum",
                    "band",
                    "dense",
                    "repeated",
                    "clustered",
                    "psd",
                    "rowscale",
                ),
                counts,
            )
        },
        "current_mixed_stages": {
            "lowrank86_median_ms": statistics.median(lowrank_samples),
            "lowrank86_samples_ms": lowrank_samples,
            "band51_median_ms": statistics.median(band_samples),
            "band51_samples_ms": band_samples,
        },
        "candidate": {
            "description": "One current exact512 dense-to-B32/common-chase wave for lowrank86 plus native-band51; preserve prefix cluster repair and band adjacent repair.",
            "raw_checks": raw_checks,
            "stage_timing": stage_timing,
            "theoretical_parent_gate_ms": MIN_PARENT_SAVING_MS,
            "proceed_to_parent": bool(
                all(check[0] for check in raw_checks.values())
                and stage_timing["paired_saving_median_ms"]
                >= MIN_PARENT_SAVING_MS
            ),
        },
        "other_route_boundaries": historical,
    }
    print("FINAL_RESULT_JSON")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
