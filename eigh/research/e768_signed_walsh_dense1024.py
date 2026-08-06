"""E768: fixed signed-Walsh similarity for mixed1024's exact31 stage.

This is a research-only/default-stream screen.  It does not patch
``submission.py``.  The raw run bypasses the dense solver's output
certificate only to classify numerical failures; the certified run restores
the production certificate and records every n1024 exact repair row.
"""

from __future__ import annotations

from contextlib import contextmanager
from collections import defaultdict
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

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e444_mixed1024_tuned_owned import masks
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e768_signed_walsh_dense1024.json"
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    watchdog("environment")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def fixed_signed_walsh(n: int, device: torch.device) -> torch.Tensor:
    """Return W=H*D with deterministic nontrivial column signs."""
    walsh = torch.ones((1, 1), device=device, dtype=torch.float32)
    while walsh.shape[0] < n:
        top = torch.cat((walsh, walsh), dim=1)
        bottom = torch.cat((walsh, -walsh), dim=1)
        walsh = torch.cat((top, bottom), dim=0)
    indices = torch.arange(n, device=device, dtype=torch.int64)
    hashed = indices * 1103515245 + 12345
    signs = torch.where(
        ((hashed >> 16) & 1) == 0,
        torch.ones((), device=device),
        -torch.ones((), device=device),
    )
    return walsh.mul_(n ** -0.5).mul_(signs[None, :])


def row_keys(matrix: torch.Tensor) -> list[tuple[float, ...]]:
    # Four entries are enough to map a certificate sub-batch back to its
    # position without transferring an entire n1024 matrix to the host.
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1], matrix[:, 7, 13]),
        dim=1,
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@contextmanager
def bypass_certificate():
    def passthrough(data, vectors, values, *args, **kwargs):
        return vectors, values

    sub._certify_eigh_output = passthrough
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@contextmanager
def audit_certificate(rotated: torch.Tensor):
    keys = row_keys(rotated)
    positions = {key: index for index, key in enumerate(keys)}
    if len(positions) != rotated.shape[0]:
        raise RuntimeError("rotated row fingerprint collision")
    state = {
        "inside": False,
        "calls": 0,
        "n1024_repair_indices": [],
        "other_eigh_shapes": [],
    }

    def certificate(*args, **kwargs):
        state["calls"] += 1
        previous = state["inside"]
        state["inside"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["inside"] = previous

    def eigh(matrix: torch.Tensor, *args, **kwargs):
        if state["inside"] and matrix.ndim == 3:
            if matrix.shape[-2:] == (1024, 1024):
                for key in row_keys(matrix):
                    if key not in positions:
                        raise RuntimeError("unmapped certificate repair row")
                    state["n1024_repair_indices"].append(positions[key])
            else:
                state["other_eigh_shapes"].append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    sub._certify_eigh_output = certificate
    torch.linalg.eigh = eigh
    try:
        yield state
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@torch.no_grad()
def rotate_input(matrix: torch.Tensor, walsh: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return (walsh.mT @ matrix) @ walsh
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def inverse_vectors(vectors: torch.Tensor, walsh: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        return walsh @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def raw_candidate(rotated: torch.Tensor, walsh: torch.Tensor):
    with bypass_certificate():
        vectors, values = sub._dense_1024_specialized(
            rotated, low_precision_sign=True
        )
    return inverse_vectors(vectors, walsh), values


@torch.no_grad()
def certified_candidate(rotated: torch.Tensor, walsh: torch.Tensor):
    vectors, values = sub._dense_1024_specialized(
        rotated, low_precision_sign=True
    )
    return inverse_vectors(vectors, walsh), values


@torch.no_grad()
def numerical_rows(
    matrix: torch.Tensor,
    output,
    profiles: list[str],
) -> list[dict]:
    vectors, values = output
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        products = matrix @ vectors
        matrix_scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = (
            products - vectors * values[:, None, :]
        ).abs().sum(dim=1).amax(dim=1) / matrix_scale
        eye = torch.eye(1024, device=matrix.device)
        orth_score = (
            vectors.mT @ vectors - eye
        ).abs().sum(dim=1).amax(dim=1)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / values.abs().amax(dim=1).clamp_min(1.0)
    finally:
        torch.set_float32_matmul_precision(previous)
    eps = torch.finfo(torch.float32).eps
    eigen_limit = 200.0 * 1024.0 * eps
    orth_limit = 0.0122
    ordering_limit = 100.0 * 1024.0 * eps
    rows = []
    for index, profile in enumerate(profiles):
        rows.append(
            {
                "exact_index": index,
                "profile": profile,
                "eigen_score": float(eigen_score[index]),
                "orthogonality_l1": float(orth_score[index]),
                "ordering_score": float(ordering_score[index]),
                "eigen_over_checker_limit": bool(
                    eigen_score[index] > eigen_limit
                ),
                "orth_over_checker_limit": bool(orth_score[index] > orth_limit),
                "ordering_over_checker_limit": bool(
                    ordering_score[index] > ordering_limit
                ),
            }
        )
    return rows


def grouped_checks(matrix, output, profiles: list[str]) -> dict:
    grouped = defaultdict(list)
    for index, profile in enumerate(profiles):
        grouped[profile].append(index)
    checks = {}
    for profile, indices in grouped.items():
        selector = torch.tensor(indices, device=matrix.device)
        local_output = (
            output[0].index_select(0, selector),
            output[1].index_select(0, selector),
        )
        checks[profile] = {
            "indices": indices,
            "checker": list(
                check_implementation(matrix.index_select(0, selector), local_output)
            ),
        }
    return checks


def timed(function, repeats: int) -> tuple[float, list[float]]:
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
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E768 fixed signed-Walsh exact31 to dense1024",
        "submission_sha256": source_hash(),
        "submission_modified": False,
        "environment": environment(),
        "default_stream_only": True,
        "secondary_streams": False,
    }
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    dense, repeated, clustered, exact, _, _ = masks(data)
    labels = mixed_labels(60, 1024, seed).cpu().tolist()
    exact_indices = exact.nonzero(as_tuple=False)[:, 0].cpu().tolist()
    profiles = [ref._MIXED_PROFILES[labels[index]] for index in exact_indices]
    exact_data = data[exact].contiguous()
    walsh = fixed_signed_walsh(1024, exact_data.device)
    orth_error = float(
        (walsh.mT @ walsh - torch.eye(1024, device=walsh.device)).abs().amax()
    )
    result["route_scope"] = {
        "counts": {
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "clustered": int(clustered.sum()),
            "exact": int(exact.sum()),
        },
        "exact_parent_indices": exact_indices,
        "exact_profiles": profiles,
        "only_exact_stage_called": True,
        "dense17_route_untouched": True,
        "repeated8_route_untouched": True,
        "clustered4_route_untouched": True,
    }
    result["walsh"] = {
        "definition": "W=H*D; H Sylvester order; D fixed LCG-bit signs",
        "max_abs_wtw_minus_i": orth_error,
        "similarity": "W.T @ A @ W",
        "inverse_vectors": "W @ Q",
        "matmul_precision": "highest",
    }

    rotated = rotate_input(exact_data, walsh)
    raw = raw_candidate(rotated, walsh)
    raw_check = check_implementation(exact_data, raw)
    raw_rows = numerical_rows(exact_data, raw, profiles)
    result["raw_dense"] = {
        "checker": list(raw_check),
        "rows": raw_rows,
        "profile_checks": grouped_checks(exact_data, raw, profiles),
    }

    with audit_certificate(rotated) as audit:
        certified = certified_candidate(rotated, walsh)
        torch.cuda.synchronize()
    certified_check = check_implementation(exact_data, certified)
    repair_indices = sorted(set(audit["n1024_repair_indices"]))
    result["certified_dense"] = {
        "checker": list(certified_check),
        "certificate_calls": audit["calls"],
        "repair_indices": repair_indices,
        "repair_count": len(repair_indices),
        "repair_fraction": len(repair_indices) / exact_data.shape[0],
        "repair_profiles": [profiles[index] for index in repair_indices],
        "other_eigh_shapes_inside_certificate": audit["other_eigh_shapes"],
        "rows": numerical_rows(exact_data, certified, profiles),
        "profile_checks": grouped_checks(exact_data, certified, profiles),
    }

    # A large certificate fallback is already a structural no-go.  Keep its
    # timing screen short; otherwise the promotion branch below can be
    # extended to the requested 12-pair parent audit.
    large_fallback = len(repair_indices) > max(2, exact_data.shape[0] // 10)
    certified_strict = bool(certified_check[0])
    repeats = 3 if (large_fallback or not certified_strict) else 12
    production_median, production_samples = timed(
        lambda: sub._e549_owned_exact1024(exact_data), repeats
    )
    candidate_median, candidate_samples = timed(
        lambda: certified_candidate(rotated, walsh), repeats
    )
    savings = [
        production - candidate
        for production, candidate in zip(production_samples, candidate_samples)
    ]
    result["stage_timing"] = {
        "repeats": repeats,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
        "target_saving_ms": 5.0,
    }
    stage_pass = bool(
        certified_strict
        and not large_fallback
        and statistics.median(savings) >= 5.0
        and sum(value > 0.0 for value in savings) == repeats
    )
    result["gate"] = {
        "certified_strict": certified_strict,
        "large_fallback": large_fallback,
        "stage_pass": stage_pass,
        "parent12_run": False,
        "rotations_run": False,
    }
    if stage_pass:
        result["decision"] = "NEEDS_PARENT12_EXTENSION"
    elif large_fallback:
        result["decision"] = "NO_GO_LARGE_CERTIFICATE_FALLBACK"
    elif not certified_strict:
        result["decision"] = "NO_GO_CHECKER"
    else:
        result["decision"] = "NO_GO_STAGE_PERFORMANCE"
    watchdog("final")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
