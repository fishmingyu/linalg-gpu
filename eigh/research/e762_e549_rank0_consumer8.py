"""Bounded E762 follow-up: two producer warps plus one 8-warp rank0 owner."""

from __future__ import annotations

import functools
import json

import torch

from research import e762_e549_rank0_warp_specialized as base


KERNEL_NAME = "e762_e549_cluster4_rank0_producer2_consumer8"
OUTPUT = base.ROOT / "results/e762_e549_rank0_consumer8.json"


def candidate_source() -> str:
    source = base.candidate_source().replace(base.KERNEL_NAME, KERNEL_NAME)
    replacements = (
        ("bar.sync 2, 960;", "bar.sync 2, 256;"),
        (
            "if (rank == 0 && warp >= 2) {",
            "if (rank == 0 && warp >= 2 && warp < 10) {",
        ),
        ("const int consumer_warps = 30;", "const int consumer_warps = 8;"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"consumer8 anchor changed: {old}")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def candidate_kernel():
    return base.sub.CUDAKernel(
        base.sub._fast_nvrtc_compile(candidate_source(), KERNEL_NAME),
        KERNEL_NAME,
    )


@torch.no_grad()
def candidate_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def write(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    base.watchdog("consumer8_start")
    result = {
        "experiment": "E762 E549 rank0 producer2 consumer8 bound",
        "submission_sha256": base.EXPECTED_HASH,
        "environment": base.environment(),
        "submission_modified": False,
        "secondary_streams": False,
        "schedule": {
            "producer": "rank0 warps0-1, named barrier count64",
            "rank0_owner": "rank0 warps2-9, named barrier count256",
            "idle_rank0_warps": "warps10-31",
            "other_owners": "ranks1-3 unchanged full CTA",
            "owner_mapping": "block mod4",
        },
        "compile_feasible": False,
        "stage_stability": [],
        "stage12": None,
        "decision": "RUNNING",
    }
    write(result)
    candidate_kernel()
    result["compile_feasible"] = True
    actual = base.matrix_for()
    exact = actual[base.exact_mask(actual)].contiguous()
    band, native = base.common_band(exact)
    result["actual_counts"] = {
        "exact": int(exact.shape[0]),
        "native_band": int(native.sum().item()),
        "common_band": int(band.shape[0]),
    }
    reference = base.ORIGINAL_CHASE(band)
    for trial in range(12):
        output = candidate_chase(band)
        torch.cuda.synchronize()
        row = {"trial": trial, **base.equality(output, reference)}
        result["stage_stability"].append(row)
        print(f"stability {trial:02d} {row}", flush=True)
        del output
        base.watchdog(f"consumer8_stability_{trial}")
    del reference
    bitwise = all(
        row["tridiagonal_bitwise_equal"]
        and row["reflectors_bitwise_equal"]
        for row in result["stage_stability"]
    )
    if not bitwise:
        result["decision"] = "NO_GO_STAGE_CORRECTNESS"
    else:
        result["stage12"] = base.paired(
            lambda: base.ORIGINAL_CHASE(band),
            lambda: candidate_chase(band),
            12,
            "stage_consumer8",
        )
        result["stage_gate"] = {
            "bitwise_12_of_12": bitwise,
            "median_saving_at_least_1_0_ms": (
                result["stage12"]["median_paired_saving_ms"] >= 1.0
            ),
        }
        result["decision"] = (
            "STAGE_PROMOTE"
            if all(result["stage_gate"].values())
            else "NO_GO_STAGE_PERFORMANCE"
        )
    base.watchdog("consumer8_finish")
    result["submission_sha256_at_finish"] = base.source_hash()
    write(result)
    print(json.dumps({
        "decision": result["decision"],
        "stage": result["stage12"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
