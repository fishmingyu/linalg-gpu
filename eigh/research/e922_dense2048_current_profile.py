"""E922: current E912 nested profile of the dense2048 recursive route."""

from __future__ import annotations

import functools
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


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
NAMES = (
    "_guarded_large_eigh",
    "spectral_split_eigh_2048",
    "spectral_split_fast_cholesky",
    "stochastic_lanczos_stats",
    "_e867_fused_lanczos3",
    "_asymmetric_split_finish",
    "cholesky_orthonormalize",
    "block_inverse_triangular_solve",
    "_owned_right_solve1024",
    "_e084_cholesky_orthonormalize512",
    "_e084_factor512",
    "_e084_solve512",
    "_e503_large_dense_recursive512_leaf",
    "_large_dense_owned_exact512_no_repair",
    "_e208_dense1024_leaf_eigh",
    "_certify_eigh_output",
)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def nested(data):
    originals = {}
    records = []
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            local_depth = depth["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            metadata = {}
            if __name == "spectral_split_fast_cholesky":
                metadata = {
                    key: kwargs.get(key)
                    for key in (
                        "sign_iterations",
                        "range_iterations",
                        "reorthogonalize_every",
                        "asymmetric_complete_qr",
                        "asymmetric_skip_final_low_cqr",
                    )
                }
            depth["value"] += 1
            begin.record(); output = __original(*args, **kwargs); end.record()
            depth["value"] -= 1
            records.append(
                (local_depth, __name, shape, metadata, begin, end)
            )
            return output

        setattr(sub, name, wrapped)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "checker": list(check_implementation(data, output)),
        "calls": [
            {
                "depth": d,
                "name": name,
                "shape": shape,
                "metadata": metadata,
                "milliseconds": float(begin.elapsed_time(end)),
            }
            for d, name, shape, metadata, begin, end in records
        ],
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    sub.custom_kernel(data); torch.cuda.synchronize()
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(11)]
    result = {
        "experiment": "E922 current dense2048 nested profile",
        "submission_sha256": digest,
        "parent_samples_ms": samples,
        "parent_median_ms": statistics.median(samples),
        "nested": nested(data),
    }
    path = ROOT / "results/e922_dense2048_current_profile_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
