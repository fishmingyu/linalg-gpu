"""First-64-column p=8 producer/far-update component gate for E549.

The production range kernel is used as a dependency-correct reflector oracle.
The independent CUDA far-update kernel is launched only after the complete
64-column oracle checkpoint, which is stricter than the required two-spatial-
block lookahead.  A chain-only kernel supplies the optimistic producer floor;
its reflectors are not used for correctness because omitting intervening
updates makes later-column reflectors invalid.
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
import threading
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.b200_band32_safe_quad import safe_source
from research.e672_e549_p8_compact_wmma import CUDA_TEMPLATE
from utils import clear_l2_cache


EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
EXPECTED_GPU_UUID = "GPU-b93c7d61-b899-bd80-69d8-ac05cd731b08"
RESULT_PATH = ROOT / "results/e695_e549_p8_first64_component.json"
DECLARED_SEED = 770002
CHECKPOINT_COLUMNS = 64
PANEL_COLUMNS = 8
TIMING_PAIRS = 12
FULL_STAGE_REFERENCE_MS = 26.48
FULL_REFLECTOR_WORK = 16832
FIRST64_REFLECTOR_WORK = 2012


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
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
        dense,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0), {
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native_band": int(native.sum().item()),
    }


def range_source(start: int, end: int, name: str) -> str:
    source = safe_source(name, quad=True)
    old = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    new = f"    for (int output_column = {start}; output_column < {end}; ++output_column) {{"
    if source.count(old) != 1:
        raise RuntimeError("E549 output-column loop changed")
    return source.replace(old, new, 1)


def chain_only_source(name: str) -> str:
    source = range_source(0, CHECKPOINT_COLUMNS, name)
    begin = source.index("        // Only rank 0 owns the prefix row/column.\n")
    end = source.rindex("        cluster.sync();")
    return source[:begin] + source[end:]


@functools.cache
def range_kernel(start: int, end: int):
    name = f"e695_e549_range_{start}_{end}"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(range_source(start, end, name), name), name
    )


@functools.cache
def chain_kernel():
    name = "e695_e549_chain_only_0_64"
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(chain_only_source(name), name), name
    )


@functools.cache
def far_kernel(use_x3: bool):
    suffix = "tf32x3" if use_x3 else "tf32x1"
    name = f"e695_e549_p8_far_update_0_64_{suffix}"
    source = (
        CUDA_TEMPLATE.replace("__KERNEL_NAME__", name)
        .replace("__USE_X3__", "true" if use_x3 else "false")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def reflector_storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


def launch_range_(matrix, reflectors, start: int, end: int):
    range_kernel(start, end).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )


@torch.no_grad()
def production_range(matrix, start: int, end: int):
    output = matrix.clone()
    reflectors = reflector_storage(matrix)
    launch_range_(output, reflectors, start, end)
    return output, reflectors


@torch.no_grad()
def chain_only(matrix):
    output = matrix.clone()
    reflectors = reflector_storage(matrix)
    chain_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def launch_far_(matrix, reflectors, use_x3: bool):
    far_kernel(use_x3).launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (matrix, reflectors, matrix.shape[0], CHECKPOINT_COLUMNS),
    )


@torch.no_grad()
def far_only(matrix, oracle_reflectors, use_x3: bool):
    output = matrix.clone()
    launch_far_(output, oracle_reflectors, use_x3)
    return output


@torch.no_grad()
def serial_component(matrix, oracle_reflectors, use_x3: bool):
    # One stream and one matrix clone.  The chain launch measures producer
    # arithmetic; the far update uses the dependency-correct oracle because
    # the chain-only reflectors after column zero are intentionally invalid.
    output = matrix.clone()
    scratch_reflectors = reflector_storage(matrix)
    chain_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, scratch_reflectors),
    )
    launch_far_(output, oracle_reflectors, use_x3)
    return output, scratch_reflectors


def difference(reference, candidate):
    delta = (reference - candidate).abs()
    scale = reference.abs().amax().clamp_min(1.0e-30)
    return {
        "bitwise_equal": bool(torch.equal(reference, candidate)),
        "max_abs": float(delta.amax().item()),
        "mean_abs": float(delta.mean().item()),
        "relative_max": float((delta.amax() / scale).item()),
        "different_elements": int(torch.count_nonzero(reference != candidate).item()),
        "candidate_finite": bool(torch.isfinite(candidate).all().item()),
        "symmetry_max": float((candidate - candidate.mT).abs().amax().item()),
    }


@torch.no_grad()
def finish_eigensolve(tridiagonal, reflectors):
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def strict_continuation(band, checkpoint_matrix, first64_reflectors):
    matrix = checkpoint_matrix.clone()
    reflectors = first64_reflectors.clone()
    launch_range_(matrix, reflectors, CHECKPOINT_COLUMNS, 1022)
    output = finish_eigensolve(matrix, reflectors)
    checked = check_implementation(band, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(checked[0]), checked[1]],
        "all_finite": finite,
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(functions, pairs: int, result):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
        print(f"timing pair={pair + 1:02d}/{pairs}", flush=True)
        watchdog(result, f"timing_{pair + 1}")
    return {
        "pairs": pairs,
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
    }


def foreign_gpu_processes():
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",", 3)]
        if len(fields) == 4 and fields[0] == EXPECTED_GPU_UUID:
            if int(fields[1]) != os.getpid():
                rows.append(fields)
    return rows


def environment_audit(stage: str):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("E695 requires CUDA_VISIBLE_DEVICES=1")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = "GPU-" + str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU at {stage}: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}")
    foreign = foreign_gpu_processes()
    if foreign:
        raise RuntimeError(f"GPU1 not exclusive at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def watchdog(result, stage: str):
    observed = source_hash()
    drift = result.get("continuous_hash_drift", [])
    result.setdefault("hash_watchdog", []).append(
        {
            "stage": stage,
            "sha256": observed,
            "matches": observed == EXPECTED_HASH,
            "continuous_drift_seen": bool(drift),
        }
    )
    if observed != EXPECTED_HASH or drift:
        raise RuntimeError(
            f"submission.py drift at {stage}: observed={observed}, drift={drift}"
        )


@torch.no_grad()
def main():
    result = {
        "experiment": "E695 E549 p8 first64 producer/far-update component",
        "expected_submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "auxiliary_streams": False,
        "prototype_scope": {
            "output_columns": [0, CHECKPOINT_COLUMNS],
            "panel_columns": PANEL_COLUMNS,
            "producer": (
                "chain-only arithmetic floor; correctness reflectors come from "
                "the production range oracle"
            ),
            "dependency_policy": (
                "far update starts only after all first64 reflectors are ready; "
                "this is stricter than the mandatory two-block lookahead"
            ),
            "full_stage_reference_ms": FULL_STAGE_REFERENCE_MS,
        },
        "continuous_hash_drift": [],
        "decision": "RUNNING",
    }
    stop = threading.Event()

    def continuous_watchdog():
        while not stop.wait(0.25):
            try:
                observed = source_hash()
            except Exception as exc:
                result["continuous_hash_drift"].append(
                    {"error": repr(exc), "time": time.time()}
                )
                return
            if observed != EXPECTED_HASH:
                result["continuous_hash_drift"].append(
                    {"sha256": observed, "time": time.time()}
                )
                return

    thread = threading.Thread(target=continuous_watchdog, daemon=True)
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit("before")
        thread.start()
        band, counts = actual_common_band()
        result["actual_counts"] = counts
        if counts != {"exact": 31, "dense_reduced": 20, "native_band": 11}:
            raise RuntimeError(f"unexpected mixed1024 partition: {counts}")

        # Compile every independent research symbol before correctness/timing.
        for start, end in ((0, 64), (64, 1022), (0, 1022)):
            range_kernel(start, end)
        chain_kernel()
        far_kernel(False)
        far_kernel(True)
        watchdog(result, "after_compile")

        checkpoint_reference, oracle_reflectors = production_range(band, 0, 64)
        checkpoint_x1 = far_only(band, oracle_reflectors, False)
        checkpoint_x3 = far_only(band, oracle_reflectors, True)
        torch.cuda.synchronize()
        result["checkpoint_0_64"] = {
            "tf32x1": difference(checkpoint_reference, checkpoint_x1),
            "tf32x3": difference(checkpoint_reference, checkpoint_x3),
        }
        watchdog(result, "checkpoint")

        result["strict_continuation"] = {
            "production_checkpoint": strict_continuation(
                band, checkpoint_reference, oracle_reflectors
            ),
            "tf32x1": strict_continuation(
                band, checkpoint_x1, oracle_reflectors
            ),
            "tf32x3": strict_continuation(
                band, checkpoint_x3, oracle_reflectors
            ),
        }
        watchdog(result, "strict_continuation")

        result["timing"] = timing(
            {
                "production_range64": lambda: production_range(band, 0, 64),
                "chain_only64": lambda: chain_only(band),
                "far_tf32x1": lambda: far_only(band, oracle_reflectors, False),
                "far_tf32x3": lambda: far_only(band, oracle_reflectors, True),
                "component_tf32x1": lambda: serial_component(
                    band, oracle_reflectors, False
                ),
                "component_tf32x3": lambda: serial_component(
                    band, oracle_reflectors, True
                ),
            },
            TIMING_PAIRS,
            result,
        )
        medians = result["timing"]["median_ms"]
        baseline64 = medians["production_range64"]
        chain64 = medians["chain_only64"]
        projections = {}
        for suffix in ("tf32x1", "tf32x3"):
            far64 = medians[f"far_{suffix}"]
            component64 = medians[f"component_{suffix}"]
            projected_component = (
                FULL_STAGE_REFERENCE_MS * component64 / baseline64
            )
            projected_perfect_overlap = (
                FULL_STAGE_REFERENCE_MS * max(chain64, far64) / baseline64
            )
            projections[suffix] = {
                "far_update_first64_ms": far64,
                "serial_component_first64_ms": component64,
                "perfect_overlap_first64_floor_ms": max(chain64, far64),
                "full_stage_projected_serial_component_ms": projected_component,
                "full_stage_projected_serial_saving_ms": (
                    FULL_STAGE_REFERENCE_MS - projected_component
                ),
                "full_stage_projected_perfect_overlap_floor_ms": (
                    projected_perfect_overlap
                ),
                "full_stage_projected_perfect_overlap_saving_ms": (
                    FULL_STAGE_REFERENCE_MS - projected_perfect_overlap
                ),
                "work_scaled_serial_saving_ms": (
                    (baseline64 - component64)
                    * FULL_REFLECTOR_WORK
                    / FIRST64_REFLECTOR_WORK
                ),
            }
        result["component_projection"] = {
            "production_range64_ms": baseline64,
            "chain_only64_ms": chain64,
            "full_stage_reference_ms": FULL_STAGE_REFERENCE_MS,
            "first64_reflector_work": FIRST64_REFLECTOR_WORK,
            "full_reflector_work": FULL_REFLECTOR_WORK,
            "variants": projections,
            "projection_gate_ms": 3.0,
        }

        fastest_optimistic = max(
            row["full_stage_projected_perfect_overlap_saving_ms"]
            for row in projections.values()
        )
        any_serial = any(
            row["full_stage_projected_serial_saving_ms"] >= 3.0
            for row in projections.values()
        )
        result["gate"] = {
            "checkpoint_compared_bitwise_and_numerically": True,
            "production_continuation_strict": result["strict_continuation"][
                "production_checkpoint"
            ]["checker"][0],
            "at_least_one_serial_projection_saves_3ms": any_serial,
            "even_perfect_overlap_best_projection_saving_ms": fastest_optimistic,
            "expand_full_pipeline": any_serial,
        }
        result["decision"] = (
            "COMPONENT_GO_EXPAND_FULL_PIPELINE"
            if any_serial
            else "NO_GO_COMPONENT_BELOW_3MS_PROJECTION"
        )
        watchdog(result, "post")
        result["environment_after"] = environment_audit("after")
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=1.0)
        result["submission_sha256_at_write"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "checkpoint": result.get("checkpoint_0_64"),
                    "strict_continuation": result.get("strict_continuation"),
                    "timing_medians": result.get("timing", {}).get("median_ms"),
                    "projection": result.get("component_projection"),
                    "gate": result.get("gate"),
                    "hash": result["submission_sha256_at_write"],
                    "result": str(RESULT_PATH),
                },
                indent=2,
            ),
            flush=True,
        )
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
