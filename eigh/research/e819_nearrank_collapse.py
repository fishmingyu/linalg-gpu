"""E819: screen algorithms that actually collapse nearrank positive768 levels."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from functools import lru_cache

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e819_nearrank_collapse_504cd8ce.json"
LOG = ROOT / "results/e819_nearrank_collapse_504cd8ce.log"


def load_submission():
    spec = importlib.util.spec_from_file_location("e819_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch uuid={uuid} stream={current}/{default}")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


def measure(function, repeats: int):
    for _ in range(2):
        output = function(); del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def direct_system(matrix):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


def root_split(matrix):
    return sub.spectral_split_fast_cholesky(
        matrix,
        range_iterations=10,
        sign_iterations=6,
        reorthogonalize_every=5,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.8086,
        block_inverse_precision="highest",
        low_precision_sign=True,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
        asymmetric_high_iterations=0,
        asymmetric_complete_qr=True,
        asymmetric_skip_final_low_cqr=True,
    )


def child_split(children):
    return sub.spectral_split_fast_cholesky(
        children,
        range_iterations=20,
        sign_iterations=9,
        reorthogonalize_every=4,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.9465730329220167,
        block_inverse_precision="highest",
        power_range_iteration=True,
        low_precision_sign=True,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
    )


def finish_boundary(matrix, vectors, values):
    batch, n, _ = matrix.shape
    rank = n // 2
    width = 8
    begin, end = rank - width, rank + width
    window = vectors[:, :, begin:end]
    local_values, rotation = torch.linalg.eigh(window.mT @ matrix @ window)
    vectors = vectors.clone()
    values = values.clone()
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


def one_level_system(matrix):
    batch = matrix.shape[0]
    basis, children = root_split(matrix)
    child_values, child_vectors = torch.linalg.eigh(children)
    low = basis[:, :, :384] @ child_vectors[:batch]
    high = basis[:, :, 384:] @ child_vectors[batch:]
    vectors = torch.cat((low, high), dim=-1)
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    return finish_boundary(matrix, vectors, values)


def two_level_system(matrix):
    batch = matrix.shape[0]
    basis, children = root_split(matrix)
    child_batch = children.shape[0]
    child_basis, grandchildren = child_split(children)
    grand_values, grand_vectors = torch.linalg.eigh(grandchildren)
    child_low = child_basis[:, :, :192] @ grand_vectors[:child_batch]
    child_high = child_basis[:, :, 192:] @ grand_vectors[child_batch:]
    child_vectors = torch.cat((child_low, child_high), dim=-1)
    child_values = torch.cat(
        (grand_values[:child_batch], grand_values[child_batch:]), dim=-1
    )
    low = basis[:, :, :384] @ child_vectors[:batch]
    high = basis[:, :, 384:] @ child_vectors[batch:]
    vectors = torch.cat((low, high), dim=-1)
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    return finish_boundary(matrix, vectors, values)


def band_reduction_lower_bound(matrix):
    reduced, _ = sub.dense_to_band32(
        matrix,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    return reduced


@lru_cache(maxsize=1)
def band768_chase_kernel():
    name = "e819_band32_n768_cluster4_lower_bound"
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 768;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 24;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def band768_chase_lower_bound(band):
    output = band.clone()
    reflectors = torch.empty(
        (band.shape[0], 768, 24, 64), device=band.device, dtype=torch.float32
    )
    band768_chase_kernel().launch(
        (band.shape[0] * 4, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output


def band_reduce_chase_lower_bound(matrix):
    band = band_reduction_lower_bound(matrix)
    return band768_chase_lower_bound(band)


def filter_bound():
    ratio = 10.0 ** (1.0 / 767.0)
    low = 0.1 * ratio**383
    high = 0.1 * ratio**384
    center = 0.5 * (low + high)
    radius = max(center - 0.1, 1.0 - center)
    normalized_half_gap = 0.5 * (high - low) / radius
    markov_degree = math.ceil(math.sqrt(1.0 / normalized_half_gap))
    power_1e2 = math.ceil(math.log(1.0e-2) / math.log(low / high))
    power_1e3 = math.ceil(math.log(1.0e-3) / math.log(low / high))
    cheb_1e2 = math.ceil(
        math.acosh(1.0 / 1.0e-2) / math.sqrt(2.0 * normalized_half_gap)
    )
    cheb_1e3 = math.ceil(
        math.acosh(1.0 / 1.0e-3) / math.sqrt(2.0 * normalized_half_gap)
    )
    return {
        "adjacent_ratio": ratio,
        "lambda_383": low,
        "lambda_384": high,
        "absolute_boundary_gap": high - low,
        "normalized_half_gap": normalized_half_gap,
        "markov_bounded_polynomial_min_degree": markov_degree,
        "plain_power_degree_for_1e2_attenuation": power_1e2,
        "plain_power_degree_for_1e3_attenuation": power_1e3,
        "chebyshev_transition_degree_estimate_1e2": cheb_1e2,
        "chebyshev_transition_degree_estimate_1e3": cheb_1e3,
        "interpretation": (
            "A bounded polynomial needs degree at least the Markov bound merely "
            "to cross the median gap; useful attenuation needs roughly 100+ "
            "Chebyshev block applications. A few-layer A@block filter cannot "
            "replace the sign/range recursion at this logspace boundary."
        ),
    }


def paired_parent(data, candidate, repeats=6):
    original = sub.nearrank_positive768_candidate

    def run(function):
        sub.nearrank_positive768_candidate = function
        try:
            return sub._nearrank1024_eigh(
                data, low_precision_projector=False, low_precision_sign=True
            )
        finally:
            sub.nearrank_positive768_candidate = original

    def production_wrapper(matrix, **kwargs):
        return original(matrix, **kwargs)

    def candidate_wrapper(matrix, **kwargs):
        return candidate(matrix)

    production_warm = run(production_wrapper)
    candidate_warm = run(candidate_wrapper)
    production_check = check_implementation(data, production_warm)
    candidate_check = check_implementation(data, candidate_warm)
    if not candidate_check[0]:
        return {
            "production_checker": list(production_check),
            "candidate_checker": list(candidate_check),
            "timing_skipped": "candidate failed full parent checker",
        }
    samples = {"production_ms": [], "candidate_ms": []}
    for iteration in range(repeats):
        order = (("production", production_wrapper), ("candidate", candidate_wrapper))
        if iteration % 2:
            order = tuple(reversed(order))
        for label, function in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); output = run(function); end.record(); end.synchronize()
            samples[f"{label}_ms"].append(float(begin.elapsed_time(end)))
            del output
    production_median = statistics.median(samples["production_ms"])
    candidate_median = statistics.median(samples["candidate_ms"])
    return {
        "production_checker": list(production_check),
        "candidate_checker": list(candidate_check),
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "saving_ms": production_median - candidate_median,
        **samples,
    }


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    captured = {}
    original = sub.nearrank_positive768_candidate

    def capture(matrix, **kwargs):
        captured["matrix"] = matrix.detach().clone()
        return original(matrix, **kwargs)

    sub.nearrank_positive768_candidate = capture
    try:
        full_output = sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )
        full_check = check_implementation(data, full_output)
    finally:
        sub.nearrank_positive768_candidate = original
    if not full_check[0] or "matrix" not in captured:
        raise RuntimeError(f"capture failed: {full_check}")
    matrix = captured["matrix"]

    candidates = {
        "production_three_level": (
            lambda value: original(value, low_precision_sign=True)
        ),
        "direct_system_eigh": direct_system,
        "one_level_split_system_n384": one_level_system,
        "two_level_split_system_n192": two_level_system,
    }
    stage = {}
    for name, function in candidates.items():
        output = function(matrix)
        stage[name] = {"checker": list(check_implementation(matrix, output))}
        del output
        stage[name]["timing"] = measure(lambda fn=function: fn(matrix), 5)

    band_matrix = band_reduction_lower_bound(matrix)
    # Compile and validate launchability before collecting cold-L2 samples.
    band768_chase_lower_bound(band_matrix)
    torch.cuda.synchronize()
    band_reduce_lower = measure(lambda: band_reduction_lower_bound(matrix), 3)
    band_chase_lower = measure(lambda: band768_chase_lower_bound(band_matrix), 3)
    band_combined_lower = measure(
        lambda: band_reduce_chase_lower_bound(matrix), 3
    )
    baseline_ms = stage["production_three_level"]["timing"]["median_ms"]
    serious = []
    for name in (
        "direct_system_eigh", "one_level_split_system_n384",
        "two_level_split_system_n192",
    ):
        candidate_ms = stage[name]["timing"]["median_ms"]
        saving = baseline_ms - candidate_ms
        stage[name]["stage_saving_ms"] = saving
        if saving >= 4.0 and stage[name]["checker"][0]:
            serious.append(name)

    parent = {}
    for name in serious:
        parent[name] = paired_parent(data, candidates[name])

    result = {
        "experiment": "E819 nearrank positive768 true level-collapse screen",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "capture": {"shape": list(matrix.shape), "full_checker": list(full_check)},
        "stage": stage,
        "band_reduction_and_chase_lower_bound": {
            "reduction_timing": band_reduce_lower,
            "chase_timing": band_chase_lower,
            "combined_timing": band_combined_lower,
            "omits": [
                "tridiagonal eigenvectors", "band reflector replay",
                "dense panel backtransform",
                "final polar/Rayleigh correction",
            ],
            "saving_before_missing_work_ms": (
                baseline_ms - band_combined_lower["median_ms"]
            ),
        },
        "known_logspace_block_filter_bound": filter_bound(),
        "serious_stage_gate_ms": 4.0,
        "serious_candidates": serious,
        "parent": parent,
        "decision": (
            "PROMOTE_PARENT_RESULT" if serious else
            "NO_GO_DIRECT_AND_FILTER_LOWER_BOUNDS"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"full_checker={full_check[0]} captured={list(matrix.shape)}",
        f"production_stage={baseline_ms:.6f}ms",
    ]
    for name, row in stage.items():
        lines.append(
            f"{name} median={row['timing']['median_ms']:.6f} "
            f"checker={row['checker'][0]} saving={row.get('stage_saving_ms', 0.0):.6f}"
        )
    lines.append(
        f"band_reduction={band_reduce_lower['median_ms']:.6f}ms "
        f"chase={band_chase_lower['median_ms']:.6f}ms "
        f"combined_lower={band_combined_lower['median_ms']:.6f}ms "
        f"pre_missing_saving={baseline_ms-band_combined_lower['median_ms']:.6f}"
    )
    lines.append(f"serious={serious} decision={result['decision']}")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
