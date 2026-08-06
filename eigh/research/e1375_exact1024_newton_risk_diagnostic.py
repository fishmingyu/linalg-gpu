"""E1375: diagnose a pre-existing Gram proxy for exact1024's second Newton."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1375_exact1024_newton_risk_diagnostic.json"
ORIGINAL = sub._e549_owned_exact1024
CASES = (
    (None, 60, 2),
    (1049, 31, 1),
    (1060, 60, 1),
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(rotation, batch, cond):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(batch, 1024, cond, benchmark_input_seed(declared), "mixed")


@contextmanager
def patched_exact(function):
    sub._e549_owned_exact1024 = function
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL


@torch.no_grad()
def capture_exact(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    with patched_exact(wrapper):
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    del output
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    return captured[0]


def gram_stats(gram):
    n = gram.shape[-1]
    error = gram.clone()
    error.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    absolute = error.abs()
    return {
        "row_l1": absolute.sum(dim=2).amax(dim=1),
        "max_abs": absolute.amax(dim=(1, 2)),
        "diag_abs": absolute.diagonal(dim1=-2, dim2=-1).amax(dim=1),
        "frobenius": torch.linalg.vector_norm(error, dim=(1, 2)),
        "mean_abs": absolute.mean(dim=(1, 2)),
    }


@torch.no_grad()
def diagnostic(matrix):
    native = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native].contiguous()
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
    band = torch.cat((reduced, band_input), dim=0)
    dense_count = dense_input.shape[0]
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        if dense_count:
            sub.dense_panel_backtransform(
                vectors[:dense_count], panels, precision="tf32"
            )
        gram0 = vectors.mT @ vectors
        stats0 = gram_stats(gram0)
        correction = gram0.mul(-0.5)
        correction.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors1 = vectors @ correction
        gram1 = vectors1.mT @ vectors1
        stats1 = gram_stats(gram1)
        normalized = sub.normalize_columns_(vectors1)
        gram1n = normalized.mT @ normalized
        stats1n = gram_stats(gram1n)
    finally:
        torch.set_float32_matmul_precision(previous)
    rows = []
    for index in range(matrix.shape[0]):
        packed_index = index if not bool(native[index]) else dense_count + int(native[:index].sum())
        row = {
            "input_index": index,
            "packed_index": packed_index,
            "native_band": bool(native[index]),
        }
        for prefix, stats in (("pre", stats0), ("one", stats1), ("one_norm", stats1n)):
            for name, values_tensor in stats.items():
                row[f"{prefix}_{name}"] = float(values_tensor[packed_index])
        rows.append(row)
    rows.sort(key=lambda row: row["one_norm_row_l1"], reverse=True)
    return {
        "exact_shape": list(matrix.shape),
        "dense_count": dense_count,
        "native_count": int(native.sum()),
        "worst_rows": rows[:12],
        "max": {
            key: max(row[key] for row in rows)
            for key in rows[0]
            if key.startswith(("pre_", "one_"))
        },
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1375 exact1024 second-Newton risk diagnostic",
        "submission_sha256": EXPECTED,
        "cases": [],
    }
    for rotation, batch, cond in CASES:
        data = matrix(rotation, batch, cond)
        exact = capture_exact(data)
        row = {"rotation": rotation, "batch": batch, "cond": cond, **diagnostic(exact)}
        result["cases"].append(row)
        print(json.dumps({
            "rotation": rotation,
            "shape": row["exact_shape"],
            "max": row["max"],
            "worst": row["worst_rows"][:3],
        }, indent=2), flush=True)
        del exact, data
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
