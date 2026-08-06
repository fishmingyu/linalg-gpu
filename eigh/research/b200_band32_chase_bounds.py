"""Quantify E549 reflector-chain and post-chain update critical-path bounds."""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
import research.b200_band32_safe_quad as safe
import research.b200_band32_dsm_pipeline as pipe
from utils import clear_l2_cache


EXPECTED_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
RESULT_PATH = ROOT / "results/b200_band32_chase_bounds.json"
ALL4_NAME = "research_b200_e549_band32_chain_only_all4"
RANK0_NAME = "research_b200_e549_band32_chain_only_rank0"
PAIRS = 24


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def chain_source(name: str, rank0_only: bool) -> str:
    source = safe.safe_source(name, quad=True)
    update = "        for (int block_wave = rank; block_wave < block_count; "
    start = source.index(update)
    end = source.rindex("        cluster.sync();")
    source = source[:start] + source[end:]
    if not rank0_only:
        return source

    v0 = (
        "        // Generate v_0 directly from the target band column.\n"
        "        if (warp == 0) {"
    )
    if source.count(v0) != 1:
        raise RuntimeError("v0 source changed")
    source = source.replace(
        v0,
        "        // Rank 0 alone constructs the chain.\n"
        "        if (rank == 0 && warp == 0) {",
        1,
    )
    begin = source.index(
        "        for (int block = 1; block < block_count; ++block) {"
    )
    finish = source.index(
        "        cluster.sync();\n\n"
        "        // Only rank 0 owns the prefix row/column.",
        begin,
    )
    chain = source[begin:finish]
    source = (
        source[:begin]
        + "        if (rank == 0) {\n"
        + chain
        + "        }\n"
        + source[finish:]
    )
    return source


@functools.cache
def kernel(rank0_only: bool):
    name = RANK0_NAME if rank0_only else ALL4_NAME
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(chain_source(name, rank0_only), name),
        name,
    )


@torch.no_grad()
def chain_only(matrix: torch.Tensor, rank0_only: bool):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel(rank0_only).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function) -> float:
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


def foreign(uuid: str):
    done = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in done.stdout.splitlines():
        fields = [x.strip() for x in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    outsiders = foreign(str(props.uuid))
    if outsiders:
        raise RuntimeError(f"assigned GPU is not exclusive: {outsiders}")

    actual = pipe.matrix_for(pipe.DECLARED_SEED)
    exact = actual[pipe.exact_mask(actual)].contiguous()
    band, native = pipe.common_band(exact)
    functions = {
        "production_complete": lambda: sub._e549_band32_to_tridiagonal_n1024(band),
        "chain_all4": lambda: chain_only(band, False),
        "chain_rank0": lambda: chain_only(band, True),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for repeat in range(PAIRS):
        shift = repeat % len(names)
        order = names[shift:] + names[:shift]
        row = {}
        for name in order:
            row[name] = timed(functions[name])
            samples[name].append(row[name])
        print(f"repeat={repeat + 1:02d}/{PAIRS} {row}", flush=True)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    result = {
        "experiment": "B200_band32_chase_bounds",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "actual_counts": {
            "exact": int(exact.shape[0]),
            "native_band": int(native.sum().item()),
            "common_band": int(band.shape[0]),
        },
        "samples_ms": samples,
        "medians_ms": medians,
        "inferred_post_chain_update_ms": (
            medians["production_complete"] - medians["chain_all4"]
        ),
        "ideal_overlap_lower_bound_ms": max(
            medians["chain_rank0"],
            medians["production_complete"] - medians["chain_all4"],
        ),
        "interpretation": {
            "chain_all4": (
                "same chain arithmetic redundantly executes on four CTAs; "
                "latency is the chain critical path, not four times its work"
            ),
            "chain_rank0": (
                "one producer CTA with the other cluster ranks idle; measures "
                "the minimum producer latency before memory/update contention"
            ),
            "dependency_floor": (
                "consumer of block b cannot overwrite C_b before v_(b+1) is "
                "published, and no next output column may start before all "
                "same-column updates finish"
            ),
        },
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
