"""E1006c: current-source adjacent-two-reflector panel-only lower bound.

The prototype derives range, chain-only, and known-reflector-update kernels
from the fully generated E1005 cp.async/quad production source.  It measures
the dependency-critical pieces of an exact two-reflector packet without
changing submission.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1006c_mixed1024_phase_profile import route_masks
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006c_e549_adjacent2_panel_5d7b5c06.json"
START, END = 62, 64
PAIRS = 24


class Captured(Exception):
    pass


def generated_source():
    original = sub._fast_nvrtc_compile
    def capture(source, name):
        raise Captured(source, name)
    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except Captured as result:
        source, name = result.args
    finally:
        sub._fast_nvrtc_compile = original
    return source, name


BASE_SOURCE, BASE_NAME = None, None


def range_source(start, end, name):
    source = BASE_SOURCE.replace(BASE_NAME, name, 1)
    old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    new = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(old) != 1:
        raise RuntimeError("output loop anchor changed")
    return source.replace(old, new, 1)


def update_only_source(start, end, name):
    source = range_source(start, end, name)
    begin = source.index("        // Generate v_0 directly from the target band column.\n")
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    marker_at = source.index(marker, begin)
    cluster_at = source.rfind("        cluster.sync();", begin, marker_at)
    if cluster_at < begin:
        raise RuntimeError("chain/update cluster edge changed")
    replacement = '''        // E1006c known-reflector packet component.
        for (int index = tid; index < block_count * storage_band;
             index += blockDim.x) {
            const int block = index / storage_band;
            const int item = index - block * storage_band;
            vectors[block][item] = reflectors[
                reflector_base
                + ((long long)output_column * max_blocks + block)
                    * storage_band + item];
        }
        __syncthreads();
        cluster.sync();

'''
    return source[:begin] + replacement + source[cluster_at + len("        cluster.sync();\n\n"):]


def chain_only_source(column, name):
    source = range_source(column, column + 1, name)
    begin = source.index("        // Only rank 0 owns the prefix row/column.\n")
    final = source.rindex("        cluster.sync();")
    return source[:begin] + source[final:]


def no_mid_cluster_source(name):
    source = range_source(START, END, name)
    final = source.rindex("        cluster.sync();")
    replacement = '''        if (output_column + 1 == 64) {
            cluster.sync();
        } else {
            // E1006c minimal two-reflector packet: retain CTA convergence,
            // but test whether 2-D block ownership removes the remote edge.
            __syncthreads();
        }'''
    return source[:final] + replacement + source[final + len("        cluster.sync();"):]


def compile_source(source, name):
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


KERNELS = {}


def kernel(kind):
    if kind in KERNELS:
        return KERNELS[kind]
    if kind == "pair":
        name = "e1006c_current_pair_62_64"
        source = range_source(START, END, name)
    elif kind == "first":
        name = "e1006c_current_column_62"
        source = range_source(START, START + 1, name)
    elif kind == "update":
        name = "e1006c_known_reflector_update_62_64"
        source = update_only_source(START, END, name)
    elif kind == "chain0":
        name = "e1006c_chain_only_62"
        source = chain_only_source(START, name)
    elif kind == "chain1":
        name = "e1006c_chain_only_63"
        source = chain_only_source(START + 1, name)
    elif kind == "prefix":
        name = "e1006c_prefix_0_62"
        source = range_source(0, START, name)
    elif kind == "pair_no_mid":
        name = "e1006c_pair_62_64_no_mid_cluster"
        source = no_mid_cluster_source(name)
    else:
        raise ValueError(kind)
    KERNELS[kind] = compile_source(source, name)
    return KERNELS[kind]


def reflector_storage(matrix):
    return torch.zeros(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device,
        dtype=torch.float32,
    )


def launch_inplace(matrix, reflectors, kind):
    kernel(kind).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    return matrix, reflectors


def run_clone(checkpoint, kind, reflectors=None):
    output = checkpoint.clone()
    if reflectors is None:
        reflectors = reflector_storage(checkpoint)
    return launch_inplace(output, reflectors, kind)


def oracle_candidate(checkpoint):
    first, reflectors = run_clone(checkpoint, "first")
    _, reflectors = run_clone(first, "chain1", reflectors)
    return run_clone(checkpoint, "update", reflectors)


def active_pair_reflectors(reflectors):
    chunks = []
    for column in (START, START + 1):
        count = (1024 - column - 2 + 31) // 32
        chunks.append(reflectors[:, column, :count, :32])
    return torch.cat([x.flatten() for x in chunks])


def difference(left, right):
    delta = (left - right).abs()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(delta.amax()),
        "different": int(torch.count_nonzero(left != right)),
    }


def event_ms(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs=PAIRS):
    for function in functions.values():
        output = function(); del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(event_ms(functions[name]))
    return {
        "samples_ms": samples,
        "median_ms": {name: statistics.median(x) for name, x in samples.items()},
    }


def kernel_only(checkpoint, first_checkpoint, reflectors):
    prod_buffers = [checkpoint.clone() for _ in range(PAIRS)]
    no_mid_buffers = [checkpoint.clone() for _ in range(PAIRS)]
    first_buffers = [checkpoint.clone() for _ in range(PAIRS)]
    update_buffers = [checkpoint.clone() for _ in range(PAIRS)]
    scratch = reflector_storage(checkpoint)
    samples = {
        "production_pair": [], "no_mid_pair": [], "first_column": [], "known_update": [],
        "chain0": [], "chain1": [],
    }
    for index in range(PAIRS):
        arms = (
            ("production_pair", lambda i=index: launch_inplace(prod_buffers[i], scratch, "pair")),
            ("no_mid_pair", lambda i=index: launch_inplace(no_mid_buffers[i], scratch, "pair_no_mid")),
            ("first_column", lambda i=index: launch_inplace(first_buffers[i], scratch, "first")),
            ("known_update", lambda i=index: launch_inplace(update_buffers[i], reflectors, "update")),
            ("chain0", lambda: launch_inplace(checkpoint, scratch, "chain0")),
            ("chain1", lambda: launch_inplace(first_checkpoint, scratch, "chain1")),
        )
        if index & 1:
            arms = tuple(reversed(arms))
        for name, function in arms:
            samples[name].append(event_ms(function))
    medians = {name: statistics.median(x) for name, x in samples.items()}
    chain_sum = medians["chain0"] + medians["chain1"]
    floor = max(chain_sum, medians["known_update"])
    return {
        "samples_ms": samples, "median_ms": medians,
        "chain_sum_ms": chain_sum,
        "perfect_chain_update_overlap_floor_ms": floor,
        "optimistic_pair_saving_ms": medians["production_pair"] - floor,
        "serial_valid_oracle_kernel_sum_ms": (
            medians["first_column"] + medians["chain1"] + medians["known_update"]
        ),
    }


@torch.no_grad()
def main():
    global BASE_SOURCE, BASE_NAME
    digest = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"frozen source drift: {digest}")
    BASE_SOURCE, BASE_NAME = generated_source()
    for kind in (
        "prefix", "pair", "pair_no_mid", "first", "update", "chain0", "chain1"
    ):
        kernel(kind)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[route_masks(data)[-1]].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False,
        symmetric_update=True, cluster_gram=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    checkpoint, _ = run_clone(band, "prefix")
    production, production_reflectors = run_clone(checkpoint, "pair")
    known, _ = run_clone(checkpoint, "update", production_reflectors)
    first, oracle_reflectors = run_clone(checkpoint, "first")
    _, oracle_reflectors = run_clone(first, "chain1", oracle_reflectors)
    oracle, _ = run_clone(checkpoint, "update", oracle_reflectors)
    no_mid_trials = []
    for trial in range(12):
        candidate, candidate_reflectors = run_clone(checkpoint, "pair_no_mid")
        no_mid_trials.append({
            "trial": trial,
            "matrix": difference(production, candidate),
            "reflectors": difference(
                active_pair_reflectors(production_reflectors),
                active_pair_reflectors(candidate_reflectors),
            ),
        })
    torch.cuda.synchronize()
    correctness = {
        "known_matrix": difference(production, known),
        "oracle_matrix": difference(production, oracle),
        "oracle_reflectors": difference(
            active_pair_reflectors(production_reflectors),
            active_pair_reflectors(oracle_reflectors),
        ),
    }
    component = paired({
        "production_pair_with_clone": lambda: run_clone(checkpoint, "pair"),
        "known_update_with_clone": lambda: run_clone(checkpoint, "update", production_reflectors),
        "chain0_with_clone": lambda: run_clone(checkpoint, "chain0"),
        "chain1_with_clone": lambda: run_clone(first, "chain1"),
        "valid_oracle_with_clone": lambda: oracle_candidate(checkpoint),
        "full_chase": lambda: sub._e549_band32_to_tridiagonal_n1024(band),
    })
    kernels = kernel_only(checkpoint, first, production_reflectors)
    production_pair = kernels["median_ms"]["production_pair"]
    fraction = max(0.0, kernels["optimistic_pair_saving_ms"] / production_pair)
    full_chase = component["median_ms"]["full_chase"]
    projected = fraction * full_chase
    blocks0 = (1024 - START - 2 + 31) // 32
    blocks1 = (1024 - START - 1 - 2 + 31) // 32
    critical_floats = 32 + max(0, blocks1 - 1) * 1024
    first_writes = blocks0 * 1024 + 2 * max(0, blocks0 - 1) * 1024
    b = 32
    result = {
        "experiment": "E1006c current cp.async adjacent2 panel lower bound",
        "submission_sha256": digest,
        "loaded_submission": str(Path(sub.__file__).resolve()),
        "batch": int(band.shape[0]), "columns": [START, END],
        "correctness": correctness,
        "no_mid_cluster_trials": no_mid_trials,
        "no_mid_cluster_all_bitwise": all(
            row["matrix"]["bitwise_equal"] and row["reflectors"]["bitwise_equal"]
            for row in no_mid_trials
        ),
        "component_with_clone": component,
        "kernel_only": kernels,
        "traffic": {
            "block_counts": [blocks0, blocks1],
            "critical_shifted_cross_floats": critical_floats,
            "first_reflector_full_update_writes": first_writes,
            "critical_write_fraction": critical_floats / first_writes,
            "two_scalar_reflector_rw_floats_per_full_block": 12 * b * b,
            "compact_pair_union_rw_lower_bound_floats_per_full_block": 6 * (b + 1) * (b + 1),
            "ideal_traffic_reduction_fraction": 1.0 - (6 * (b + 1) * (b + 1)) / (12 * b * b),
        },
        "optimistic_full_chase_projection_ms": projected,
        "no_mid_cluster_pair_timing": paired({
            "production": lambda: run_clone(checkpoint, "pair"),
            "candidate": lambda: run_clone(checkpoint, "pair_no_mid"),
        }),
        "gate_projection_at_least_0p5ms": projected >= 0.5,
        "note": "Projection grants perfect overlap of both serial chains with the known-reflector update and therefore is an optimistic upper bound.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
