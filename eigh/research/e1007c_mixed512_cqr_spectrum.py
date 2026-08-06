"""E1007c: route-tagged CQR/Gram audit for frozen mixed512.

Run with the frozen submission first on PYTHONPATH, for example:
  CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/tmp/e1007c_frozen:. .venv/bin/python \
    research/e1007c_mixed512_cqr_spectrum.py
"""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007c_mixed512_cqr_spectrum_7417ba4a.json"
CQR_NAMES = (
    "cholesky_orthonormalize",
    "_rankdef_cqr96",
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_e084_cholesky_orthonormalize256",
    "_e084_cholesky_orthonormalize512",
)


def source_hash() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def gram_row(matrix: torch.Tensor, route: str, name: str, index: int):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    eigenvalues = torch.linalg.eigvalsh(gram)
    largest = eigenvalues[:, -1]
    smallest = eigenvalues[:, 0]
    positive_smallest = smallest.clamp_min(
        torch.finfo(matrix.dtype).eps * largest.clamp_min(1.0)
    )
    condition = largest / positive_smallest
    diagonal = gram.diagonal(dim1=-2, dim2=-1)
    identity_error = (
        gram - torch.diag_embed(torch.ones_like(diagonal))
    ).abs().sum(dim=1).amax(dim=1)
    return {
        "route": route,
        "function": name,
        "index": index,
        "shape": list(matrix.shape),
        "lambda_min": {
            "min": float(smallest.min().item()),
            "median": float(smallest.median().item()),
            "max": float(smallest.max().item()),
        },
        "lambda_max": {
            "min": float(largest.min().item()),
            "median": float(largest.median().item()),
            "max": float(largest.max().item()),
        },
        "condition": {
            "min": float(condition.min().item()),
            "median": float(condition.median().item()),
            "max": float(condition.max().item()),
        },
        "gram_l1_identity_error": {
            "min": float(identity_error.min().item()),
            "median": float(identity_error.median().item()),
            "max": float(identity_error.max().item()),
        },
    }


@torch.no_grad()
def audit_route(route: str, function, matrix: torch.Tensor):
    rows = []
    originals = {name: getattr(sub, name) for name in CQR_NAMES}
    counts = {name: 0 for name in CQR_NAMES}
    for name, original in originals.items():
        @functools.wraps(original)
        def wrapper(matrix, *args, __name=name, __original=original, **kwargs):
            index = counts[__name]
            counts[__name] += 1
            rows.append(gram_row(matrix, route, __name, index))
            return __original(matrix, *args, **kwargs)
        setattr(sub, name, wrapper)
    try:
        output = function(matrix)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return rows, check_implementation(matrix, output)


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed} from {sub.__file__}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    masks = sub.mixed_profile_masks(data)
    counts = {name: int(mask.sum().item()) for name, mask in masks.items()}
    lowrank = data[masks["lowrank"]].contiguous()
    pooled = torch.cat(
        (data[masks["dense"]], data[masks["psd"]]), dim=0
    ).contiguous()
    lowrank_rows, lowrank_check = audit_route(
        "lowrank", sub._e212_mixed_lowrank512, lowrank
    )
    pooled_rows, pooled_check = audit_route(
        "dense_psd_pooled", sub.mixed_dense_fast, pooled
    )
    result = {
        "experiment": "E1007c mixed512 route-tagged CQR Gram audit",
        "submission_file": str(Path(sub.__file__).resolve()),
        "submission_sha256": observed,
        "device": torch.cuda.get_device_name(),
        "default_stream": True,
        "declared_seed": 770001,
        "actual_seed": benchmark_input_seed(770001),
        "profile_counts": counts,
        "route_shapes": {
            "lowrank": list(lowrank.shape),
            "dense_psd_pooled": list(pooled.shape),
        },
        "lowrank_check": lowrank_check,
        "pooled_check": pooled_check,
        "checkpoints": lowrank_rows + pooled_rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
