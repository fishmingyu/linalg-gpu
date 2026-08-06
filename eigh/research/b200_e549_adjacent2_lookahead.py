"""Adjacent-two-column B32 lookahead/component prototype on B200.

This research-only screen keeps the production CUDA tile update association.
It derives three current-source kernels for columns [62, 64):

* the exact production pair;
* an update-only pair that loads already-produced reflectors and replays the
  same local diagonal/cross update DAG;
* one-column chain-only kernels used on valid fixed checkpoints.

The update-only path is an optimistic component, not a candidate by itself.
The valid oracle path executes column 62 fully, builds column 63's chain from
that checkpoint, then replays both columns from the original checkpoint.  It
exposes how much construction-critical first-column work a true two-block
lookahead producer must avoid/overlap.  No p8/distant compact-WY association
is used and ``submission.py`` is never edited.
"""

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
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.b200_band32_safe_quad import safe_source
from utils import clear_l2_cache


EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
RESULT_PATH = ROOT / "results/b200_e549_adjacent2_lookahead.json"
DECLARED_SEED = 770002
PAIR_LOW = 62
PAIR_HIGH = 64
PAIRS = 48
KERNEL_PAIRS = 24


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("prototype requires the default CUDA stream")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == EXPECTED_GPU_UUID
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def actual_common_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    return band, {
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native_band": int(native.sum().item()),
    }


def range_source(start, end, name):
    source = safe_source(name, quad=True)
    old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    new = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(old) != 1:
        raise RuntimeError("output-column loop changed")
    return source.replace(old, new, 1)


def update_only_source(start, end, name):
    source = range_source(start, end, name)
    begin_marker = "        // Generate v_0 directly from the target band column.\n"
    end_marker = "        // Only rank 0 owns the prefix row/column.\n"
    begin = source.index(begin_marker)
    end = source.index(end_marker, begin)
    replacement = '''        // Known-reflector lower bound: load this column's local
        // reflector chain, then preserve the production prefix/diagonal/cross
        // arithmetic and address order exactly.
        for (int index = tid; index < block_count * storage_band;
             index += blockDim.x) {
            const int block = index / storage_band;
            const int item = index - block * storage_band;
            vectors[block][item] = reflectors[
                reflector_base
                + ((long long)output_column * max_blocks + block)
                    * storage_band
                + item];
        }
        __syncthreads();
        cluster.sync();

'''
    return source[:begin] + replacement + source[end:]


def chain_only_source(start, end, name):
    source = range_source(start, end, name)
    begin_marker = "        // Only rank 0 owns the prefix row/column.\n"
    begin = source.index(begin_marker)
    end = source.rindex("        cluster.sync();")
    # Keep the column-final cluster barrier so all rank-0 reflector writes are
    # visible before returning, but omit every matrix mutation.
    return source[:begin] + source[end:]


@functools.cache
def range_kernel(start, end):
    name = f"b200_adj2_range_{start}_{end}"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(range_source(start, end, name), name), name
    )


@functools.cache
def update_only_kernel():
    name = "b200_adj2_known_reflector_update_62_64"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(
            update_only_source(PAIR_LOW, PAIR_HIGH, name), name
        ),
        name,
    )


@functools.cache
def chain_only_kernel(column):
    name = f"b200_adj2_chain_only_{column}"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(
            chain_only_source(column, column + 1, name), name
        ),
        name,
    )


def reflector_storage(matrix):
    return torch.zeros(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def launch_range(matrix, start, end, reflectors=None):
    if reflectors is None:
        reflectors = reflector_storage(matrix)
    range_kernel(start, end).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return matrix, reflectors


@torch.no_grad()
def production_range(checkpoint, start, end, reflectors=None):
    output = checkpoint.clone()
    return launch_range(output, start, end, reflectors)


@torch.no_grad()
def known_reflector_update(checkpoint, reflectors):
    output = checkpoint.clone()
    launch_known_reflector_update_(output, reflectors)
    return output


@torch.no_grad()
def launch_known_reflector_update_(output, reflectors):
    update_only_kernel().launch(
        (output.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output


@torch.no_grad()
def chain_only(checkpoint, column, reflectors=None):
    output = checkpoint.clone()
    if reflectors is None:
        reflectors = reflector_storage(checkpoint)
    chain_only_kernel(column).launch(
        (output.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def oracle_candidate(checkpoint):
    # This is valid but deliberately redundant: the first full update exists
    # only to give the second producer its dependency-correct checkpoint.
    first, reflectors = production_range(
        checkpoint, PAIR_LOW, PAIR_LOW + 1
    )
    _, reflectors = chain_only(
        first, PAIR_LOW + 1, reflectors
    )
    output = known_reflector_update(checkpoint, reflectors)
    return output, reflectors


def difference(left, right):
    delta = (left - right).abs()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(delta.amax().item()),
        "different_elements": int(torch.count_nonzero(left != right).item()),
    }


def timed(function):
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


def paired(functions, pairs):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for pair in range(pairs):
        shift = pair % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            samples[name].append(timed(functions[name]))
        print(f"timing pair={pair + 1:02d}/{pairs}", flush=True)
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
    }


def timed_launch(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    function()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end))


@torch.no_grad()
def kernel_only_components(checkpoint, first_checkpoint, oracle_reflectors):
    """Exclude full-matrix clone/allocation from each two-column component."""
    production_buffers = [checkpoint.clone() for _ in range(KERNEL_PAIRS)]
    update_buffers = [checkpoint.clone() for _ in range(KERNEL_PAIRS)]
    production_reflectors = reflector_storage(checkpoint)
    chain0_reflectors = reflector_storage(checkpoint)
    chain1_reflectors = reflector_storage(checkpoint)
    samples = {
        "production_pair_kernel": [],
        "production_first_column_kernel": [],
        "known_reflector_update_pair_kernel": [],
        "chain0_kernel": [],
        "chain1_kernel": [],
    }
    # Warm all compiled paths before consuming one-shot pristine buffers.
    warm = checkpoint.clone()
    launch_range(warm, PAIR_LOW, PAIR_HIGH, production_reflectors)
    warm = checkpoint.clone()
    launch_known_reflector_update_(warm, oracle_reflectors)
    chain_only_kernel(PAIR_LOW).launch(
        (checkpoint.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (checkpoint, chain0_reflectors),
    )
    chain_only_kernel(PAIR_LOW + 1).launch(
        (checkpoint.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (first_checkpoint, chain1_reflectors),
    )
    torch.cuda.synchronize()

    for pair in range(KERNEL_PAIRS):
        arms = (
            (
                "production_pair_kernel",
                lambda pair=pair: launch_range(
                    production_buffers[pair],
                    PAIR_LOW,
                    PAIR_HIGH,
                    production_reflectors,
                ),
            ),
            (
                "known_reflector_update_pair_kernel",
                lambda pair=pair: launch_known_reflector_update_(
                    update_buffers[pair], oracle_reflectors
                ),
            ),
            (
                "chain0_kernel",
                lambda: chain_only_kernel(PAIR_LOW).launch(
                    (checkpoint.shape[0] * 4, 1, 1),
                    (1024, 1, 1),
                    (checkpoint, chain0_reflectors),
                ),
            ),
            (
                "chain1_kernel",
                lambda: chain_only_kernel(PAIR_LOW + 1).launch(
                    (checkpoint.shape[0] * 4, 1, 1),
                    (1024, 1, 1),
                    (first_checkpoint, chain1_reflectors),
                ),
            ),
        )
        order = arms if pair % 2 == 0 else tuple(reversed(arms))
        for label, function in order:
            samples[label].append(timed_launch(function))
        # A one-column production kernel is timed on a fresh buffer after the
        # pair buffer has served its one-shot pair measurement.  This row is
        # only used for the valid-oracle lower bound, not pair correctness.
        single = checkpoint.clone()
        samples["production_first_column_kernel"].append(
            timed_launch(
                lambda single=single: launch_range(
                    single,
                    PAIR_LOW,
                    PAIR_LOW + 1,
                    production_reflectors,
                )
            )
        )
        print(f"kernel-only pair={pair + 1:02d}/{KERNEL_PAIRS}", flush=True)
    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }
    chain_sum = medians["chain0_kernel"] + medians["chain1_kernel"]
    update = medians["known_reflector_update_pair_kernel"]
    production = medians["production_pair_kernel"]
    return {
        "samples_ms": samples,
        "median_ms": medians,
        "chain_sum_ms": chain_sum,
        "perfect_overlap_floor_ms": max(chain_sum, update),
        "optimistic_pair_saving_ms": production - max(chain_sum, update),
        "valid_oracle_kernel_sum_ms": (
            medians["production_first_column_kernel"]
            + medians["chain1_kernel"]
            + update
        ),
    }


def block_count(column):
    return (1024 - column - 2 + 31) // 32


@torch.no_grad()
def main():
    environment = assert_environment()
    band, counts = actual_common_band()
    checkpoint, _ = production_range(band, 0, PAIR_LOW)
    production, oracle_reflectors = production_range(
        checkpoint, PAIR_LOW, PAIR_HIGH
    )
    known = known_reflector_update(checkpoint, oracle_reflectors)
    oracle, candidate_reflectors = oracle_candidate(checkpoint)
    torch.cuda.synchronize()
    correctness = {
        "known_reflector_update_vs_production": difference(production, known),
        "oracle_candidate_vs_production": difference(production, oracle),
        "oracle_reflectors_vs_production": difference(
            oracle_reflectors, candidate_reflectors
        ),
    }

    first_checkpoint, first_reflectors = production_range(
        checkpoint, PAIR_LOW, PAIR_LOW + 1
    )
    functions = {
        "production_pair": lambda: production_range(
            checkpoint, PAIR_LOW, PAIR_HIGH
        ),
        "known_reflector_update_pair": lambda: known_reflector_update(
            checkpoint, oracle_reflectors
        ),
        "chain0_fixed_checkpoint": lambda: chain_only(
            checkpoint, PAIR_LOW
        ),
        "chain1_fixed_checkpoint": lambda: chain_only(
            first_checkpoint, PAIR_LOW + 1
        ),
        "valid_oracle_end_to_end": lambda: oracle_candidate(checkpoint),
        "full_chase": lambda: sub._e549_band32_to_tridiagonal_n1024(band),
    }
    timing = paired(functions, PAIRS)
    kernel_only = kernel_only_components(
        checkpoint, first_checkpoint, oracle_reflectors
    )
    medians = timing["median_ms"]
    chain_sum = (
        medians["chain0_fixed_checkpoint"]
        + medians["chain1_fixed_checkpoint"]
    )
    update = medians["known_reflector_update_pair"]
    production_pair_ms = medians["production_pair"]
    perfect_overlap_floor = max(chain_sum, update)
    pairs_in_full_chase = (1024 - 2 + 1) // 2
    optimistic_pair_saving = production_pair_ms - perfect_overlap_floor
    optimistic_projection = optimistic_pair_saving * pairs_in_full_chase
    kernel_pair = kernel_only["median_ms"]["production_pair_kernel"]
    kernel_optimistic_fraction = (
        kernel_only["optimistic_pair_saving_ms"] / kernel_pair
    )
    kernel_optimistic_projection = (
        medians["full_chase"] * kernel_optimistic_fraction
    )

    m0 = block_count(PAIR_LOW)
    m1 = block_count(PAIR_LOW + 1)
    critical_floats = 32 + max(0, m1 - 1) * 1024
    full_first_update_writes = (
        m0 * 1024 + 2 * max(0, m0 - 1) * 1024
    )
    traffic = {
        "block_counts": [m0, m1],
        "second_chain_critical_shifted_cross_floats": critical_floats,
        "first_column_full_update_stored_floats": full_first_update_writes,
        "critical_fraction_of_full_first_update_writes": (
            critical_floats / full_first_update_writes
        ),
        "derivation": (
            "v0 needs 32 updated values; each later P1 block needs one "
            "32x32 shifted cross composed of 31x31 C_k, one D_(k+1) "
            "column, and one C_(k+1) corner"
        ),
        "locality": (
            "the two reflector layers have support union B+p-1=33; exact "
            "fusion still needs two-block lookahead because adjacent unions "
            "share the boundary consumed by the next producer"
        ),
    }
    bitwise = all(row["bitwise_equal"] for row in correctness.values())
    result = {
        "experiment": "B200 E549 adjacent-two-column lookahead screen",
        "submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "environment": environment,
        "actual_counts": counts,
        "segment": [PAIR_LOW, PAIR_HIGH],
        "correctness": correctness,
        "timing": timing,
        "component_model": {
            "chain_sum_ms": chain_sum,
            "known_reflector_update_ms": update,
            "production_pair_ms": production_pair_ms,
            "perfect_chain_update_overlap_floor_ms": perfect_overlap_floor,
            "optimistic_pair_saving_ms": optimistic_pair_saving,
            "full_pair_count": pairs_in_full_chase,
            "optimistic_full_chase_projection_ms": optimistic_projection,
            "valid_oracle_end_to_end_ms": medians["valid_oracle_end_to_end"],
            "full_chase_ms": medians["full_chase"],
            "kernel_only": kernel_only,
            "kernel_only_optimistic_saving_fraction": (
                kernel_optimistic_fraction
            ),
            "kernel_only_optimistic_full_chase_projection_ms": (
                kernel_optimistic_projection
            ),
        },
        "traffic_and_dependency": traffic,
        "gate": {
            "bitwise_component_prototype": bitwise,
            "optimistic_projection_at_least_0_5ms": (
                kernel_optimistic_projection >= 0.5
            ),
            "oracle_end_to_end_faster": (
                medians["valid_oracle_end_to_end"] < production_pair_ms
            ),
        },
        "decision": (
            "COMPONENT_GO_REQUIRES_SYNC_BOUND"
            if bitwise and kernel_optimistic_projection >= 0.5
            else "NO_GO_COMPONENT"
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during prototype")
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
