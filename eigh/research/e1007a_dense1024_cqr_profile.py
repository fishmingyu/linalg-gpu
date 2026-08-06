"""E1007a enumerate pure-dense1024 CQR callsites, spectra, and stage costs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007a_dense1024_cqr_profile_7417ba4a.json"
ORIGINAL512 = sub._e084_cholesky_orthonormalize512
ORIGINAL256 = sub._e084_cholesky_orthonormalize256
ORIGINAL_GENERIC = sub.cholesky_orthonormalize


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix():
    return generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")


def synchronized_ms(function):
    clear_l2_cache(); torch.cuda.synchronize(); begin = time.perf_counter_ns()
    output = function(); torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def measure(function, repeats=20):
    for _ in range(3):
        output = function(); del output
    samples = [synchronized_ms(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@contextmanager
def capture(records):
    def invoke(family, original, value, args, kwargs):
        index = sum(row["family"] == family for row in records)
        records.append(
            {
                "family": family,
                "index": index,
                "shape": list(value.shape),
                "kwargs": {
                    key: item for key, item in kwargs.items()
                    if isinstance(item, (int, float, str, bool))
                },
                "value": value.detach().clone(),
            }
        )
        return original(value, *args, **kwargs)

    def cqr512(value, *args, **kwargs):
        return invoke("cqr512", ORIGINAL512, value, args, kwargs)

    def cqr256(value, *args, **kwargs):
        return invoke("cqr256", ORIGINAL256, value, args, kwargs)

    def generic(value, *args, **kwargs):
        return invoke("generic", ORIGINAL_GENERIC, value, args, kwargs)

    sub._e084_cholesky_orthonormalize512 = cqr512
    sub._e084_cholesky_orthonormalize256 = cqr256
    sub.cholesky_orthonormalize = generic
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL512
        sub._e084_cholesky_orthonormalize256 = ORIGINAL256
        sub.cholesky_orthonormalize = ORIGINAL_GENERIC


@torch.no_grad()
def spectrum(value):
    indices = torch.linspace(
        0, value.shape[0] - 1, 8, device=value.device
    ).round().to(torch.int64)
    sample = value.index_select(0, indices).double()
    gram = sample.mT @ sample
    mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
    alpha = 2.05 * mean
    eigenvalues = torch.linalg.eigvalsh(gram / alpha[:, :, None])
    condition = eigenvalues[:, -1] / eigenvalues[:, 0]
    return {
        "sample_indices": [int(x) for x in indices.cpu()],
        "scaled_lambda_min_min": float(eigenvalues[:, 0].min()),
        "scaled_lambda_min_median": float(eigenvalues[:, 0].median()),
        "scaled_lambda_max_max": float(eigenvalues[:, -1].max()),
        "scaled_lambda_max_median": float(eigenvalues[:, -1].median()),
        "condition_max": float(condition.max()),
        "condition_median": float(condition.median()),
        "lambda_max_over_mean_max": float(
            (eigenvalues[:, -1] * 2.05).max()
        ),
    }


@torch.no_grad()
def components(value, kwargs):
    gram_precision = kwargs.get("gram_precision", "highest")
    ridge = float(kwargs.get("ridge", 1.0e-5))
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = value.mT @ value
    torch.set_float32_matmul_precision(previous)
    factors = sub._e084_factor512(gram, ridge)
    return {
        "complete_cqr": measure(lambda: ORIGINAL512(value, **kwargs)),
        "gram": measure(
            lambda: _gram(value, gram_precision)
        ),
        "potrf_factor": measure(lambda: sub._e084_factor512(gram, ridge)),
        "right_solve": measure(lambda: sub._e084_solve512(value, factors)),
    }


def _gram(value, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    result = value.mT @ value
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError("source drift")
    data = matrix(); records = []
    with capture(records):
        output = sub.custom_kernel(data)
    checker = list(check_implementation(data, output)); del output
    result_records = []
    for row in records:
        value = row.pop("value")
        row["spectrum"] = spectrum(value)
        if row["family"] == "cqr512":
            row["components"] = components(value, row["kwargs"])
        elif row["family"] == "cqr256":
            row["components"] = {
                "complete_cqr": measure(lambda: ORIGINAL256(value, **row["kwargs"]))
            }
        else:
            row["components"] = {
                "complete_cqr": measure(lambda: ORIGINAL_GENERIC(value, **row["kwargs"]))
            }
        result_records.append(row)
    result = {
        "experiment": "E1007a pure dense1024 explicit CQR callsite profile",
        "source_sha256": EXPECTED,
        "checker": checker,
        "call_count": len(result_records),
        "calls": result_records,
        "static_callsite_map": {
            "cqr512_0": "root low basis after range iteration 3",
            "root_final_low": "skipped; root complete QR owns it",
            "child_final_low": "skipped; child complete QR owns it",
        },
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
