"""E1633: prove the direct-band mathematical boundary on current E1632.

This experiment replaces

    band32 -> tridiagonal -> twisted vectors -> sparse band replay

with an oracle eigendecomposition of the already-produced band32 matrix.  It
does not propose the system eigensolver as a submission path; it verifies that
the remaining dense-panel replay and exact-route ordering close correctly when
the band solver returns eigenvectors directly in band coordinates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
DECLARED_SEED = 770002


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def route_masks(data: torch.Tensor) -> tuple[torch.Tensor, ...]:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius2 = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius2.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact


def timed(function, repeats: int) -> dict:
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def prepare_band(matrix: torch.Tensor):
    native = sub._e549_native_band32_mask(matrix)
    dense_input = matrix[~native].contiguous()
    native_input = matrix[native].contiguous()
    if dense_input.shape[0]:
        reduced, panels = sub.dense_to_band32(
            dense_input,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
            cluster_gram=True,
        )
    else:
        reduced, panels = dense_input, []
    band = torch.cat((reduced, native_input), dim=0)
    # dense_to_band32 intentionally reuses storage outside the authoritative
    # semibandwidth-63 region.  The production B32 chase ignores those slots;
    # a direct solver must explicitly consume only the logical symmetric band.
    n = band.shape[-1]
    index = torch.arange(n, device=band.device)
    logical = (index[:, None] - index[None, :]).abs() <= 63
    band = torch.where(logical, 0.5 * (band + band.mT), 0.0).contiguous()
    return native, dense_input, native_input, band, panels


@torch.no_grad()
def direct_band_oracle(matrix: torch.Tensor):
    native, dense_input, _, band, panels = prepare_band(matrix)
    values, vectors = torch.linalg.eigh(band)
    dense_count = dense_input.shape[0]
    if dense_count:
        dense_vectors = sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(),
            panels,
            precision="highest",
        )
    else:
        dense_vectors = vectors[:0]
    if not bool(native.any()):
        return dense_vectors, values
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[~native] = dense_vectors
    output_values[~native] = values[:dense_count]
    output_vectors[native] = vectors[dense_count:]
    output_values[native] = values[dense_count:]
    return output_vectors, output_values


@torch.no_grad()
def main() -> None:
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {digest}")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")

    data = generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(DECLARED_SEED),
        "mixed",
    )
    dense, repeated, clustered, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    native, dense_input, native_input, band, panels = prepare_band(exact_data)

    # Oracle band factors and the complete direct-band output.
    band_values, band_vectors = torch.linalg.eigh(band)
    output = direct_band_oracle(exact_data)
    torch.cuda.synchronize()

    band_checker = list(check_implementation(band, (band_vectors, band_values)))
    parent_checker = list(check_implementation(exact_data, output))

    def current_band_tail():
        tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
        vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        return vectors, values

    def oracle_band_only():
        return torch.linalg.eigh(band)

    def oracle_replay_only():
        return sub.dense_panel_backtransform(
            band_vectors[: dense_input.shape[0]].contiguous(),
            panels,
            precision="highest",
        )

    timings = {
        "prepare_band": timed(lambda: prepare_band(exact_data), 6),
        "current_chase_solve_sparse_replay": timed(current_band_tail, 6),
        "oracle_system_eigh_on_band": timed(oracle_band_only, 6),
        "oracle_dense_panel_replay": timed(oracle_replay_only, 8),
        "complete_oracle_direct_band": timed(
            lambda: direct_band_oracle(exact_data), 6
        ),
        "current_owned_exact1024": timed(
            lambda: sub._e549_owned_exact1024(exact_data), 6
        ),
    }

    report = {
        "experiment": "E1633 direct-band oracle mathematical boundary",
        "submission_sha256": digest,
        "device": torch.cuda.get_device_name(device),
        "default_queue_only": True,
        "declared_seed": DECLARED_SEED,
        "actual_seed": benchmark_input_seed(DECLARED_SEED),
        "route_counts": {
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "clustered": int(clustered.sum()),
            "exact": int(exact.sum()),
            "exact_dense_reduced": int(dense_input.shape[0]),
            "exact_native_band": int(native_input.shape[0]),
        },
        "band_checker": band_checker,
        "complete_exact_checker": parent_checker,
        "timings": timings,
        "interpretation": {
            "oracle_only": True,
            "purpose": (
                "Prove that direct band-basis eigenvectors can bypass the "
                "B32 chase, tridiagonal solve, and sparse band replay while "
                "retaining the existing dense-panel replay."
            ),
        },
    }
    path = ROOT / "results/e1633_direct_band_oracle.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
