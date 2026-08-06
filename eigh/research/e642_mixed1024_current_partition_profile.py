"""Current-hash mixed1024 partition economics on the default CUDA stream."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"


def masks(data: torch.Tensor):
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
    exact = ~(dense | repeated | clustered)
    return dense, repeated, clustered, exact


@torch.no_grad()
def repeated_solver(matrix: torch.Tensor):
    q, l = sub.mixed_repeated_krylov_eigh(matrix, seed_width=112)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    q = 0.5 * q @ (3.0 * eye - q.mT @ q)
    torch.set_float32_matmul_precision(previous)
    return q, l


def timed(function, repeats=12):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("non-default CUDA stream")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    dense, repeated, clustered, exact = masks(data)
    groups = {
        "dense": data[dense].contiguous(),
        "repeated": data[repeated].contiguous(),
        "clustered": data[clustered].contiguous(),
        "exact": data[exact].contiguous(),
    }
    functions = {
        "dense": lambda: sub._dense_1024_specialized(
            groups["dense"], low_precision_sign=True
        ),
        "repeated": lambda: repeated_solver(groups["repeated"]),
        "clustered": lambda: sub._e549_clustered1024(groups["clustered"]),
        "exact": lambda: sub._e549_owned_exact1024(groups["exact"]),
        "parent": lambda: sub.custom_kernel(data),
    }
    result = {
        "source_sha256": digest,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "counts": {name: matrix.shape[0] for name, matrix in groups.items()},
        "rows": {},
    }
    for name, function in functions.items():
        matrix = data if name == "parent" else groups[name]
        output = function()
        checker = check_implementation(matrix, output)
        del output
        row = timed(function)
        row["checker"] = checker
        result["rows"][name] = row
        print(name, row, flush=True)
    result["submission_modified"] = False
    Path("results/e642_mixed1024_current_partition_profile.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
