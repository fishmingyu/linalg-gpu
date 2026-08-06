"""E1657: component ledger for E1632 lower-main and production-tail B32 chase."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1657_current_b32_chain_update_ledger.json"
MAIN_CHAIN = "e1657_b32_lower_main_chain_only"
TAIL_CHAIN = "e1657_b32_tail_chain_only"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0), {
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native": int(native.sum()),
    }


def chain_only(source, old_name, new_name):
    source = source.replace(old_name, new_name, 1)
    begin_marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(begin_marker) != 1:
        raise RuntimeError("chain/update boundary changed")
    begin = source.index(begin_marker)
    # The production diamond rewrite makes the column-final rendezvous
    # conditional, so it is not the last standalone ``cluster.sync`` token.
    # Retain that rendezvous while deleting the common prefix/update body.
    end_marker = "        if (!diamond_first) cluster.sync();"
    if source.count(end_marker) != 1:
        raise RuntimeError("column-final diamond rendezvous changed")
    end = source.index(end_marker, begin)
    replacement = (
        "        // E1657 diagnostic: retain the complete reflector producer "
        "and omit prefix/tile updates.\n"
    )
    return source[:begin] + replacement + source[end:]


@functools.cache
def main_chain_kernel():
    source = chain_only(
        sub._e1208_b32_main_source(), sub._E1208_B32_MAIN_NAME, MAIN_CHAIN
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, MAIN_CHAIN), MAIN_CHAIN)


@functools.cache
def tail_chain_kernel():
    source = chain_only(
        sub._e1208_b32_tail_source(), sub._E1208_B32_TAIL_NAME, TAIL_CHAIN
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, TAIL_CHAIN), TAIL_CHAIN)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def launch(matrix, kernel):
    output = matrix.clone()
    reflectors = storage(matrix)
    kernel.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def main_full(matrix):
    return launch(matrix, sub._e1208_b32_main_kernel())


@torch.no_grad()
def tail_full(matrix):
    return launch(matrix, sub._e1208_b32_tail_kernel())


@torch.no_grad()
def tail_checkpoint(matrix):
    output, reflectors = main_full(matrix)
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (output, matrix.shape[0]),
    )
    torch.cuda.synchronize()
    del reflectors
    return output


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(production, chain, pairs=24):
    for function in (production, chain, chain, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "chain_only": []}
    differences = []
    for pair in range(pairs):
        order = (("production", production), ("chain_only", chain))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        differences.append(local["production"] - local["chain_only"])
    production_median = statistics.median(samples["production"])
    chain_median = statistics.median(samples["chain_only"])
    return {
        "production_median_ms": production_median,
        "chain_only_median_ms": chain_median,
        "inferred_update_ms": production_median - chain_median,
        "perfect_overlap_floor_ms": max(
            chain_median, production_median - chain_median
        ),
        "paired_difference_median_ms": statistics.median(differences),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    # E1632's diamond schedule advances the next-column producer from ready
    # words published inside the update body.  Removing that body is not a
    # valid component experiment: it leaves the producer waiting forever.
    # Record the coupling and use E1659's non-invasive clock instrumentation.
    if "ready0" in sub._e1208_b32_main_source():
        result = {
            "experiment": "E1657 E1632 B32 chain/update component ledger",
            "submission_sha256": digest(),
            "decision": "NO_GO_INVALID_DECOMPOSITION",
            "reason": (
                "the lower-main diamond producer consumes readiness words "
                "published by the update body; chain-only deletion deadlocks"
            ),
            "replacement": "research/e1659_b32_main_dependency_clock.py",
            "submission_modified": False,
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return
    matrix, counts = common_band()
    checkpoint = tail_checkpoint(matrix)
    main_row = paired(
        lambda: main_full(matrix),
        lambda: launch(matrix, main_chain_kernel()),
    )
    tail_row = paired(
        lambda: tail_full(checkpoint),
        lambda: launch(checkpoint, tail_chain_kernel()),
    )
    result = {
        "experiment": "E1657 E1632 B32 chain/update component ledger",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "counts": counts,
        "main": main_row,
        "tail": tail_row,
        "combined": {
            "production_ms": (
                main_row["production_median_ms"]
                + tail_row["production_median_ms"]
            ),
            "chain_only_ms": (
                main_row["chain_only_median_ms"]
                + tail_row["chain_only_median_ms"]
            ),
            "inferred_update_ms": (
                main_row["inferred_update_ms"]
                + tail_row["inferred_update_ms"]
            ),
            "segmentwise_perfect_overlap_floor_ms": (
                main_row["perfect_overlap_floor_ms"]
                + tail_row["perfect_overlap_floor_ms"]
            ),
        },
        "caveat": "chain-only reflectors after the first column are not dependency-valid because matrix updates are omitted; this is an optimistic component floor",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
