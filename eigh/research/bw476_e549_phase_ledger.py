"""Phase ledger for frozen E549 native-band common-wave owned exact path."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
RESULT_PATH = ROOT / "results/e620_e549_phase_ledger.json"
EFFECTIVE_SEED = 770044
STAGES = (
    "native_mask",
    "partition_and_dense_to_b32",
    "common_band_chase",
    "common_tridiagonal_solve",
    "two_high_polar",
    "operator_replay",
    "dense_panel_backtransform",
    "scatter",
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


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
    return ~(dense | repeated | clustered), stats


@torch.no_grad()
def profiled_owned(matrix):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(len(STAGES) + 1)]
    events[0].record()

    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    native_any = bool(native_band.any())
    events[1].record()

    if not native_any:
        band, panels = sub.dense_to_band32(
            matrix, precision="tf32", save_panels=True
        )
        dense_count = matrix.shape[0]
    else:
        dense_input = matrix[dense_mask].contiguous()
        band_input = matrix[native_band].contiguous()
        if dense_input.shape[0]:
            reduced, panels = sub.dense_to_band32(
                dense_input, precision="tf32", save_panels=True
            )
        else:
            reduced, panels = dense_input, []
        band = torch.cat((reduced, band_input), dim=0)
        dense_count = dense_input.shape[0]
    events[2].record()

    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    events[3].record()
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    events[4].record()

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        identity = torch.eye(1024, device=matrix.device).expand(
            matrix.shape[0], -1, -1
        )
        for _ in range(2):
            vectors = 0.5 * vectors @ (
                3.0 * identity - vectors.mT @ vectors
            )
    finally:
        torch.set_float32_matmul_precision(previous)
    events[5].record()

    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    events[6].record()
    if dense_count:
        dense_vectors = sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(),
            panels,
            precision="highest",
        )
    else:
        dense_vectors = vectors[:0]
    events[7].record()

    if not native_any:
        output = (dense_vectors, values)
    else:
        output_vectors = torch.empty_like(matrix)
        output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
        output_vectors[dense_mask] = dense_vectors
        output_values[dense_mask] = values[:dense_count]
        output_vectors[native_band] = vectors[dense_count:]
        output_values[native_band] = values[dense_count:]
        output = (output_vectors, output_values)
    events[8].record()
    events[-1].synchronize()
    elapsed = {
        name: float(events[index].elapsed_time(events[index + 1]))
        for index, name in enumerate(STAGES)
    }
    return output, elapsed, native_band


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("not on default queue")
    props = torch.cuda.get_device_properties(device)

    data = generate_input(60, 1024, 2, EFFECTIVE_SEED, "mixed")
    mask, stats = exact_mask(data)
    exact = data[mask].contiguous()
    labels = mixed_labels(60, 1024, EFFECTIVE_SEED)
    exact_indices = torch.nonzero(mask, as_tuple=False).flatten()
    exact_labels = labels[mask]
    native = sub._e549_native_band32_mask(exact)
    torch.cuda.synchronize()

    rows = []
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    for local_index, full_index in enumerate(exact_indices.cpu().tolist()):
        label_index = int(exact_labels[local_index].item())
        rows.append(
            {
                "local_index": local_index,
                "full_index": full_index,
                "profile": ref._MIXED_PROFILES[label_index],
                "native_band": bool(native[local_index].item()),
                "dynamic": float(dynamic[full_index].item()),
                "trace_frobenius_ratio": float(ratio[full_index].item()),
            }
        )

    for _ in range(3):
        output, _, _ = profiled_owned(exact)
        del output
    samples = {name: [] for name in STAGES}
    total_samples = []
    checked = None
    for repeat in range(16):
        clear_l2_cache()
        output, elapsed, observed_native = profiled_owned(exact)
        total = sum(elapsed.values())
        for name, value in elapsed.items():
            samples[name].append(value)
        total_samples.append(total)
        if repeat == 0:
            checked = check_implementation(exact, output)
            if not torch.equal(observed_native, native):
                raise RuntimeError("native mask changed between runs")
        del output
        print(f"repeat={repeat + 1:02d}/16 total={total:.6f} stages={elapsed}", flush=True)

    medians = {name: statistics.median(values) for name, values in samples.items()}
    largest = max(medians, key=medians.get)
    grouped = defaultdict(lambda: {"count": 0, "native": 0})
    for row in rows:
        grouped[row["profile"]]["count"] += 1
        grouped[row["profile"]]["native"] += int(row["native_band"])
    result = {
        "experiment": "BW476_phase_ledger",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "effective_seed": EFFECTIVE_SEED,
        "declared_seed": EFFECTIVE_SEED - 42,
        "exact_count": int(mask.sum().item()),
        "native_count": int(native.sum().item()),
        "dense_reduction_count": int((~native).sum().item()),
        "full_profile_counts": dict(Counter(ref._MIXED_PROFILES[int(x)] for x in labels.cpu().tolist())),
        "exact_profile_counts": dict(grouped),
        "exact_rows": rows,
        "checker": {"good": bool(checked[0]), "message": checked[1]},
        "stage_samples_ms": samples,
        "stage_medians_ms": medians,
        "total_samples_ms": total_samples,
        "total_median_ms": statistics.median(total_samples),
        "largest_stage": {
            "name": largest,
            "median_ms": medians[largest],
            "at_least_3ms": medians[largest] >= 3.0,
        },
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
