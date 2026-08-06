"""E1001c: capture late-CQR call order and Gram condition evolution.

Research-only, source locked to E994.  Uses the default CUDA queue and
synchronized execution; it does not create CUDA streams or events.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1001c_late_cqr_conditions_e33fa851.json"
CASES = {
    "dense1024": (60, 1024, 2, "dense", 75342),
    "nearrank1024": (60, 1024, 0, "nearrank", 770005),
    "rankdef512": (640, 512, 0, "rankdef", 770003),
}


def digest() -> str:
    # Permit loading the frozen E994 module from an isolated PYTHONPATH when
    # the shared working submission advances during parallel research.
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(spec) -> torch.Tensor:
    batch, n, cond, case, declared = spec
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared), case
    )


@torch.no_grad()
def sampled_gram_stats(value: torch.Tensor, count: int = 8) -> dict:
    batch, rows, rank = value.shape
    if batch <= count:
        indices = torch.arange(batch, device=value.device)
    else:
        indices = torch.linspace(
            0, batch - 1, count, device=value.device
        ).round().to(torch.int64)
    sample = value.index_select(0, indices).to(torch.float64)
    gram = sample.mT @ sample
    eigenvalues = torch.linalg.eigvalsh(gram)
    smallest = eigenvalues[:, 0]
    largest = eigenvalues[:, -1]
    condition = largest / smallest.clamp_min(torch.finfo(torch.float64).tiny)
    diagonal_mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    return {
        "shape": list(value.shape),
        "sample_indices": indices.cpu().tolist(),
        "finite": bool(torch.isfinite(value).all().item()),
        "lambda_min_min": float(smallest.min()),
        "lambda_min_median": float(smallest.median()),
        "lambda_max_max": float(largest.max()),
        "lambda_max_over_diag_mean_max": float(
            (largest / diagonal_mean).max()
        ),
        "condition_max": float(condition.max()),
        "condition_median": float(condition.median()),
    }


@contextlib.contextmanager
def capture_calls(case: str, records: list[dict]):
    original512 = sub._e084_cholesky_orthonormalize512
    original256 = sub._e084_cholesky_orthonormalize256
    original192 = sub._rankdef_cqr192

    def invoke(label, original, matrix, args, kwargs):
        row = {
            "family": label,
            "index": sum(item["family"] == label for item in records),
            "kwargs": {
                key: value
                for key, value in kwargs.items()
                if isinstance(value, (int, float, str, bool))
            },
            "before": sampled_gram_stats(matrix),
        }
        result = original(matrix, *args, **kwargs)
        row["after"] = sampled_gram_stats(result)
        records.append(row)
        print(case, label, row["index"], row["before"], flush=True)
        return result

    def wrapped512(matrix, *args, **kwargs):
        return invoke("cqr512", original512, matrix, args, kwargs)

    def wrapped256(matrix, *args, **kwargs):
        return invoke("cqr256", original256, matrix, args, kwargs)

    def wrapped192(matrix, *args, **kwargs):
        return invoke("cqr192", original192, matrix, args, kwargs)

    if case == "dense1024":
        sub._e084_cholesky_orthonormalize512 = wrapped512
        sub._e084_cholesky_orthonormalize256 = wrapped256
    else:
        sub._rankdef_cqr192 = wrapped192
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = original512
        sub._e084_cholesky_orthonormalize256 = original256
        sub._rankdef_cqr192 = original192


@torch.no_grad()
def call_with_exact_audit(data: torch.Tensor, case: str):
    original = torch.linalg.eigh
    exact = {"calls": 0, "rows": 0}

    def audited(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == data.shape[-1]:
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return original(value, *args, **kwargs)

    records: list[dict] = []
    torch.linalg.eigh = audited
    try:
        with capture_calls(case, records):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original
    return output, exact, records


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    result = {
        "experiment": "E1001c late CQR condition capture",
        "source_sha256": observed,
        "default_queue_only": True,
        "cases": {},
    }
    for name, spec in CASES.items():
        print("case", name, flush=True)
        data = matrix_for(spec)
        output, exact, records = call_with_exact_audit(data, name)
        result["cases"][name] = {
            "spec": list(spec),
            "checker": list(check_implementation(data, output)),
            "exact_parent": exact,
            "calls": records,
        }
        del data, output
        torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
