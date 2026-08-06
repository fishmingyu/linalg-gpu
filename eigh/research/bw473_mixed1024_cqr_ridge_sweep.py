"""Route-local ridge sweep for mixed1024 exact35's first failing CQR.

The first-nonfinite trace shows finite Gram inputs entering the custom POTRF,
then NaNs in the factor.  This harness floors only the root batch35 POTRF
ridge and leaves the child batch70 CQR, leaf solver, boundary EVD, and final
Newton unchanged.  It tests raw (pre-certificate) output; exact fallback is
never counted as approximate correctness.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw471_mixed1024_approx_certified_fallback import (
    exact_group,
    raw_certificate_passthrough,
    strict_official_scores,
    tensor_record,
)
from research.tmp_mixed1024_owned import mixed_labels


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ORIGINAL_POTRF = sub._e084_potrf256_strided
ORIGINAL_EIGH = torch.linalg.eigh
RIDGES = (
    1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4,
    1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1, 3.0e-1, 1.0,
)


@contextmanager
def root_ridge_floor(floor: float):
    def wrapped(matrix, diagonal_scale, **kwargs):
        # Root CQR has batch35 and rank512.  The child CQR has batch70/rank256.
        if matrix.shape[0] == 35 and kwargs["leading_dimension"] in (512, 256):
            kwargs["ridge"] = max(float(kwargs["ridge"]), floor)
        return ORIGINAL_POTRF(matrix, diagonal_scale, **kwargs)

    sub._e084_potrf256_strided = wrapped
    try:
        yield
    finally:
        sub._e084_potrf256_strided = ORIGINAL_POTRF


@contextmanager
def diagnostic_boundary_owned(capture: dict):
    """Bypass the terminal exception only to expose upstream/output health."""
    def wrapped(matrix, *args, **kwargs):
        if tuple(matrix.shape) == (70, 96, 96):
            finite = torch.isfinite(matrix).flatten(1).all(dim=1)
            capture["finite_local_count"] = int(finite.sum())
            capture["finite_local_indices"] = torch.nonzero(
                finite, as_tuple=False
            )[:, 0].cpu().tolist()
            vectors, values = sub._small_n96_eigh(matrix)
            return values, vectors
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapped
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


def wall_ms(function):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - begin), output


@torch.no_grad()
def raw_variant(source: torch.Tensor, floor: float, capture: dict):
    with (
        root_ridge_floor(floor),
        diagnostic_boundary_owned(capture),
        raw_certificate_passthrough(),
    ):
        return sub._dense_1024_specialized(
            source, low_precision_sign=True
        )


@torch.no_grad()
def evaluate(source: torch.Tensor, profiles: list[str], floor: float) -> dict:
    result = {"ridge_floor": floor}
    capture = {}
    try:
        elapsed, output = wall_ms(lambda: raw_variant(source, floor, capture))
        vectors, values = output
        finite = (
            torch.isfinite(vectors).flatten(1).all(dim=1)
            & torch.isfinite(values).all(dim=1)
        )
        result.update({
            "exception": None,
            "approximate_ms_single": elapsed,
            "boundary_diagnostic_owned_not_candidate": True,
            "boundary_finite_local_count": capture.get("finite_local_count"),
            "boundary_finite_local_indices": capture.get("finite_local_indices"),
            "finite_count": int(finite.sum()),
            "finite_indices": torch.nonzero(finite, as_tuple=False)[:, 0].cpu().tolist(),
            "finite_profiles": [
                profiles[index]
                for index in torch.nonzero(finite, as_tuple=False)[:, 0].cpu().tolist()
            ],
        })
        if bool(finite.all()):
            scores = strict_official_scores(source, vectors, values)
            result.update({
                "strict_safe_count": int(scores["safe"].sum()),
                "strict_safe_indices": torch.nonzero(
                    scores["safe"], as_tuple=False
                )[:, 0].cpu().tolist(),
                "strict_safe_profiles": [
                    profiles[index]
                    for index in torch.nonzero(scores["safe"], as_tuple=False)[:, 0].cpu().tolist()
                ],
                "strict_official": tensor_record(scores),
            })
        else:
            result["strict_safe_count"] = 0
    except Exception as error:
        result.update({
            "exception": repr(error),
            "finite_count": 0,
            "strict_safe_count": 0,
        })
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw473_mixed1024_cqr_ridge_sweep.json",
    )
    args = parser.parse_args()
    sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"submission changed: {sha}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    source, permutation, grouped_offset, counts, _ = exact_group(data)
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    original_indices = permutation[grouped_offset:].cpu().tolist()
    profiles = [
        ref._MIXED_PROFILES[int(labels[index])] for index in original_indices
    ]
    variants = []
    # Warm all owned CUDA code before recording a wall-clock sample.  The
    # baseline is expected to throw at its boundary EVD and is diagnostic only.
    for floor in RIDGES:
        record = evaluate(source, profiles, floor)
        variants.append(record)
        print(json.dumps({
            key: record.get(key)
            for key in (
                "ridge_floor", "exception", "approximate_ms_single",
                "finite_count", "strict_safe_count"
            )
        }), flush=True)

    finite_gate = [row for row in variants if row["finite_count"] >= 30]
    safe_gate = [row for row in finite_gate if row["strict_safe_count"] >= 30]
    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": DECLARED_SEED, "actual": ACTUAL_SEED},
        "counts": {"dense": counts[0], "repeated": counts[1], "exact": counts[2]},
        "exact_profiles": profiles,
        "variants": variants,
        "finite_gate_ge_30": [row["ridge_floor"] for row in finite_gate],
        "strict_gate_ge_30": [row["ridge_floor"] for row in safe_gate],
        "decision": (
            "continue to paired exact-branch timing"
            if safe_gate
            else "close: root CQR ridge removes some/all NaNs but raw approximate strict-safe gate is below 30/35"
        ),
        "submission_modified": False,
    }
    final_sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during sweep: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
