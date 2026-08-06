"""Research-only n1024 B64 chase/replay feasibility gate for E549."""

from __future__ import annotations

import contextlib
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
from research import prototype_exact1024 as proto
from utils import clear_l2_cache


EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
PREVIOUS_E549_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
EXPECTED_GPU_UUID = "GPU-b93c7d61-b899-bd80-69d8-ac05cd731b08"
RESULT_PATH = ROOT / "results/e696_e549_b64_chase_replay.json"
DECLARED_SEED = 770002
N = 1024
BANDWIDTH = 64
STORAGE_BAND = 64
MAX_BLOCKS = 16
CHASE_PAIRS = 16
REPLAY_PAIRS = 12
OWNED_PAIRS = 16
PARENT_PAIRS = 32
CHASE_NAME = "e696_e549_band64_n1024_cluster4_safe_quad"
ORIGINAL_OWNED = sub._e549_owned_exact1024
REPLAY_CONFIGS = (
    {"window": 16, "block_cols": 64, "num_warps": 8},
    {"window": 32, "block_cols": 64, "num_warps": 8},
)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def address_audit() -> dict[str, object]:
    allocation = N * MAX_BLOCKS * STORAGE_BAND
    rows = []
    maximum_block_count = 0
    maximum_index = -1
    minimum_last_length = BANDWIDTH
    maximum_last_length = 0
    for column in range(N - 2):
        remaining = N - column - 2
        block_count = (remaining + BANDWIDTH - 1) // BANDWIDTH
        if not 1 <= block_count <= MAX_BLOCKS:
            raise RuntimeError(
                f"unsafe block_count column={column}: {block_count}"
            )
        last_block = block_count - 1
        support_start = column + 1 + last_block * BANDWIDTH
        length = min(BANDWIDTH, N - support_start)
        if not 1 <= length <= STORAGE_BAND:
            raise RuntimeError(
                f"unsafe final length column={column}: {length}"
            )
        first_index = (column * MAX_BLOCKS + last_block) * STORAGE_BAND
        final_index = first_index + length - 1
        if final_index >= allocation:
            raise RuntimeError(
                f"reflector OOB column={column}: {final_index} >= {allocation}"
            )
        maximum_block_count = max(maximum_block_count, block_count)
        maximum_index = max(maximum_index, final_index)
        minimum_last_length = min(minimum_last_length, length)
        maximum_last_length = max(maximum_last_length, length)
        if column in (0, 1, N - 4, N - 3):
            rows.append(
                {
                    "column": column,
                    "remaining": remaining,
                    "block_count": block_count,
                    "last_block": last_block,
                    "last_support_start": support_start,
                    "last_length": length,
                    "last_reflector_index": final_index,
                }
            )
    return {
        "audited_columns": N - 2,
        "allocation_elements_per_matrix": allocation,
        "maximum_block_count": maximum_block_count,
        "minimum_last_block_length": minimum_last_length,
        "maximum_last_block_length": maximum_last_length,
        "maximum_reflector_index": maximum_index,
        "maximum_index_in_bounds": maximum_index < allocation,
        "boundary_rows": rows,
        "template_correction": (
            "bandwidth63 needs ceil(1022/63)=17 blocks; the requested safe "
            "max_blocks16 layout therefore uses actual bandwidth64"
        ),
    }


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


def actual_data():
    return generate_input(
        60, 1024, 2, benchmark_input_seed(DECLARED_SEED), "mixed"
    )


@torch.no_grad()
def make_common_band(exact, *, save_panels: bool):
    native = sub._e549_native_band32_mask(exact)
    dense_input = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    if dense_input.shape[0]:
        reduced, panels = sub.dense_to_band32(
            dense_input,
            precision="tf32",
            save_panels=save_panels,
            symmetric_update=True,
        )
    else:
        reduced, panels = dense_input, []
    band = torch.cat((reduced, native_input), dim=0)
    return band, panels, native


def chase_source() -> str:
    source = safe_source(CHASE_NAME, quad=True)
    if source.count("constexpr int bandwidth = 32;") != 1:
        raise RuntimeError("B32 bandwidth anchor changed")
    if source.count("constexpr int max_blocks = 32;") != 1:
        raise RuntimeError("B32 max_blocks anchor changed")
    source = source.replace(
        "constexpr int bandwidth = 32;",
        "constexpr int bandwidth = 64;",
        1,
    ).replace(
        "constexpr int max_blocks = 32;",
        "constexpr int max_blocks = 16;",
        1,
    )
    # Runtime guard backs up the exhaustive host address audit.
    anchor = (
        "        const int block_count = "
        "(remaining + bandwidth - 1) / bandwidth;\n"
    )
    if source.count(anchor) != 1:
        raise RuntimeError("block_count anchor changed")
    source = source.replace(
        anchor,
        anchor + "        if (block_count > max_blocks) return;\n",
        1,
    )
    return source


@functools.cache
def chase_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(chase_source(), CHASE_NAME), CHASE_NAME
    )


@torch.no_grad()
def b64_chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], N, MAX_BLOCKS, STORAGE_BAND),
        device=matrix.device,
        dtype=torch.float32,
    )
    chase_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def off_tridiagonal_max(matrix) -> float:
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    lower = matrix.diagonal(offset=-1, dim1=-2, dim2=-1)
    tri = torch.diag_embed(diagonal)
    tri += torch.diag_embed(lower, offset=-1)
    tri += torch.diag_embed(lower, offset=1)
    return float((matrix - tri).abs().amax().item())


def replay_b64(vectors, reflectors, config):
    return proto.band_backtransform_precomputed_wy_n1024_tuned(
        vectors,
        reflectors,
        bandwidth=BANDWIDTH,
        max_blocks=MAX_BLOCKS,
        precision_pattern=(True, True, True),
        window=config["window"],
        block_cols=config["block_cols"],
        num_warps=config["num_warps"],
    )


def polar2(vectors):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors


def check_output(matrix, output):
    checked = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(checked[0]), checked[1]],
        "all_finite": finite,
        "passed": bool(checked[0] and finite),
    }


@torch.no_grad()
def band_candidate_from_reduced(band, config):
    tridiagonal, reflectors = b64_chase(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    vectors = replay_b64(vectors, reflectors, config)
    vectors = polar2(vectors)
    return vectors, values


@torch.no_grad()
def candidate_owned(exact, config):
    band, panels, native = make_common_band(exact, save_panels=True)
    dense_count = int((~native).sum().item())
    vectors, values = band_candidate_from_reduced(band, config)
    if dense_count:
        dense_vectors = sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(), panels, precision="highest"
        )
    else:
        dense_vectors = vectors[:0]
    if not bool(native.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(exact)
    output_values = torch.empty(exact.shape[:-1], device=exact.device)
    dense_mask = ~native
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native] = vectors[dense_count:]
    output_values[native] = values[dense_count:]
    return output_vectors, output_values


@contextlib.contextmanager
def patched_owned(config):
    sub._e549_owned_exact1024 = lambda matrix: candidate_owned(matrix, config)
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def parent(data, config=None):
    if config is None:
        return sub.custom_kernel(data)
    with patched_owned(config):
        return sub.custom_kernel(data)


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


def paired(production, candidate, pairs, label, result):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    old, new, savings, orders = [], [], [], []
    for pair_index in range(pairs):
        arms = (("production", production), ("candidate", candidate))
        if pair_index % 2:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        old.append(row["production"])
        new.append(row["candidate"])
        savings.append(row["production"] - row["candidate"])
        orders.append(",".join(name for name, _ in arms))
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
        watchdog(result, f"{label}_{pair_index + 1}")
        if pair_index % 8 == 7:
            foreign = foreign_gpu_processes()
            if foreign:
                raise RuntimeError(f"GPU1 lost exclusivity during {label}: {foreign}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
        "orders": orders,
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


def environment_audit(stage):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("E696 requires CUDA_VISIBLE_DEVICES=1")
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


def watchdog(result, stage):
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
        "experiment": "E696 E549 n1024 B64 chase/replay feasibility",
        "expected_submission_sha256": EXPECTED_HASH,
        "hash_transition": {
            "previous_e549_result_sha256": PREVIOUS_E549_HASH,
            "current_sha256": EXPECTED_HASH,
            "intervening_change": (
                "E690 dense2048 route-only Newton combo; no overlap with E549"
            ),
        },
        "submission_modified": False,
        "auxiliary_streams": False,
        "candidate": {
            "symbol": CHASE_NAME,
            "n": N,
            "bandwidth": BANDWIDTH,
            "storage_band": STORAGE_BAND,
            "max_blocks": MAX_BLOCKS,
            "cluster_ctas": 4,
        },
        "address_audit": address_audit(),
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
        data = actual_data()
        exact = data[exact_mask(data)].contiguous()
        band, _, native = make_common_band(exact, save_panels=False)
        result["actual_counts"] = {
            "mixed": int(data.shape[0]),
            "exact": int(exact.shape[0]),
            "dense_reduced": int((~native).sum().item()),
            "native_band": int(native.sum().item()),
        }
        expected_counts = {
            "mixed": 60,
            "exact": 31,
            "dense_reduced": 20,
            "native_band": 11,
        }
        if result["actual_counts"] != expected_counts:
            raise RuntimeError(f"unexpected actual partition: {result['actual_counts']}")

        chase_kernel()
        watchdog(result, "after_compile")
        candidate_tri, candidate_reflectors = b64_chase(band)
        production_tri, production_reflectors = (
            sub._e549_band32_to_tridiagonal_n1024(band)
        )
        torch.cuda.synchronize()
        candidate_tri_vectors, candidate_values = (
            sub._e549_tridiag_solve1024(candidate_tri)
        )
        _, production_values = sub._e549_tridiag_solve1024(production_tri)
        value_scale = production_values.abs().amax().clamp_min(1.0e-30)
        result["chase_correctness"] = {
            "candidate_finite": bool(torch.isfinite(candidate_tri).all().item()),
            "candidate_off_tridiagonal_max": off_tridiagonal_max(candidate_tri),
            "production_off_tridiagonal_max": off_tridiagonal_max(production_tri),
            "tridiagonal_solve_value_max_abs": float(
                (candidate_values - production_values).abs().amax().item()
            ),
            "tridiagonal_solve_value_relative_max": float(
                ((candidate_values - production_values).abs().amax() / value_scale).item()
            ),
        }
        result["chase16"] = paired(
            lambda: sub._e549_band32_to_tridiagonal_n1024(band),
            lambda: b64_chase(band),
            CHASE_PAIRS,
            "chase16",
            result,
        )
        chase_saving = result["chase16"]["paired_saving_median_ms"]
        candidate_offtri = result["chase_correctness"][
            "candidate_off_tridiagonal_max"
        ]
        production_offtri = result["chase_correctness"][
            "production_off_tridiagonal_max"
        ]
        result["chase_gate"] = {
            "candidate_offtridiagonal_no_worse_than_production": (
                candidate_offtri <= max(1.0e-5, 1.05 * production_offtri)
            ),
            "candidate_chase_faster": chase_saving > 0.0,
            "paired_saving_ms": chase_saving,
        }
        if not all(
            (
                result["chase_gate"][
                    "candidate_offtridiagonal_no_worse_than_production"
                ],
                result["chase_gate"]["candidate_chase_faster"],
            )
        ):
            result["decision"] = "NO_GO_B64_CHASE_NOT_BETTER"
        else:
            result["replay_screens"] = []
            passing = []
            for config in REPLAY_CONFIGS:
                replay = replay_b64(
                    candidate_tri_vectors, candidate_reflectors, config
                )
                replay = polar2(replay)
                row = {
                    "config": dict(config),
                    "band_check": check_output(
                        band, (replay, candidate_values)
                    ),
                }
                result["replay_screens"].append(row)
                print(f"replay screen {row}", flush=True)
                if row["band_check"]["passed"]:
                    passing.append(dict(config))
                watchdog(result, f"replay_screen_{config['window']}")

            if not passing:
                result["decision"] = "NO_GO_NO_CORRECT_B64_REPLAY"
            else:
                # Pick by direct replay timing only after all candidates pass
                # strict/finite correctness.
                result["replay_timings"] = {}
                for config in passing:
                    label = f"w{config['window']}_c{config['block_cols']}"
                    result["replay_timings"][label] = paired(
                        lambda: sub._e549_sparse_wy1024_replay(
                            candidate_tri_vectors, production_reflectors
                        ),
                        lambda config=config: replay_b64(
                            candidate_tri_vectors, candidate_reflectors, config
                        ),
                        REPLAY_PAIRS,
                        f"replay_{label}",
                        result,
                    )
                selected = min(
                    passing,
                    key=lambda config: result["replay_timings"][
                        f"w{config['window']}_c{config['block_cols']}"
                    ]["candidate_median_ms"],
                )
                result["selected_replay"] = selected
                candidate_exact = candidate_owned(exact, selected)
                result["exact31_check"] = check_output(exact, candidate_exact)
                del candidate_exact
                if not result["exact31_check"]["passed"]:
                    result["decision"] = "NO_GO_EXACT31_CORRECTNESS"
                else:
                    result["owned16"] = paired(
                        lambda: ORIGINAL_OWNED(exact),
                        lambda: candidate_owned(exact, selected),
                        OWNED_PAIRS,
                        "owned16",
                        result,
                    )
                    owned_saving = result["owned16"][
                        "paired_saving_median_ms"
                    ]
                    result["owned_gate"] = {
                        "saving_at_least_3ms": owned_saving >= 3.0,
                        "paired_saving_ms": owned_saving,
                    }
                    if owned_saving < 3.0:
                        result["decision"] = "NO_GO_REPLAY_EATS_CHASE_SAVING"
                    else:
                        candidate_parent = parent(data, selected)
                        result["mixed1024_check"] = check_output(
                            data, candidate_parent
                        )
                        del candidate_parent
                        if not result["mixed1024_check"]["passed"]:
                            result["decision"] = "NO_GO_MIXED_PARENT_CORRECTNESS"
                        else:
                            result["parent32"] = paired(
                                lambda: parent(data, None),
                                lambda: parent(data, selected),
                                PARENT_PAIRS,
                                "parent32",
                                result,
                            )
                            result["parent_gate"] = {
                                "positive_paired_saving": (
                                    result["parent32"][
                                        "paired_saving_median_ms"
                                    ] > 0.0
                                )
                            }
                            result["decision"] = (
                                "GO_B64_ROUTE"
                                if result["parent_gate"][
                                    "positive_paired_saving"
                                ]
                                else "NO_GO_PARENT_NO_BENEFIT"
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
        sub._e549_owned_exact1024 = ORIGINAL_OWNED
        result["submission_sha256_at_write"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "address_audit": result.get("address_audit"),
                    "chase_correctness": result.get("chase_correctness"),
                    "chase16": result.get("chase16"),
                    "replay_screens": result.get("replay_screens"),
                    "replay_timings": result.get("replay_timings"),
                    "selected_replay": result.get("selected_replay"),
                    "exact31_check": result.get("exact31_check"),
                    "owned16": result.get("owned16"),
                    "mixed1024_check": result.get("mixed1024_check"),
                    "parent32": result.get("parent32"),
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
