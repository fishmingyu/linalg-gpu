"""E910: current-hash nested profile for dense1024 and nearrank1024."""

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


EXPECTED_HASH = "c3be9baf95931906ec5690023e1bc14b5573d32cec96ce646b8b21252b0faf65"
NAMES = (
    "_dense_1024_specialized",
    "dense512_manual_eigh",
    "_nearrank1024_eigh",
    "nearrank1024_qr_candidate",
    "nearrank_positive768_candidate",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "compact_wy_orthogonalize_1024x384",
    "mixed_qr_active",
    "_nearrank_complete_qr768",
    "_e084_cholesky_orthonormalize512",
    "_e084_factor512",
    "_e084_solve512",
    "_nearrank_recursive_orthogonalize",
    "_rankdef_cqr192",
    "_rankdef_right_solve192",
    "_rankdef_cqr96",
    "_rankdef_right_solve96",
    "_e507_dense1024_leaf_eigh_skip_newton",
    "_certify_eigh_output",
)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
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
        def wrapper(*args, __name=name, __original=original, **kwargs):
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
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(
                (local_depth, __name, shape, metadata, begin, end)
            )
            return output

        setattr(sub, name, wrapper)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    calls = [
        {
            "depth": local_depth,
            "name": name,
            "shape": shape,
            "metadata": metadata,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for local_depth, name, shape, metadata, begin, end in records
    ]
    return {
        "checker": list(check_implementation(data, output)),
        "calls": calls,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    cases = {
        "dense1024": generate_input(
            60, 1024, 2, benchmark_input_seed(75342), "dense"
        ),
        "nearrank1024": generate_input(
            60, 1024, 0, benchmark_input_seed(770005), "nearrank"
        ),
    }
    result = {
        "experiment": "E910 shared n1024 current nested profile",
        "submission_sha256": digest,
        "cases": {},
    }
    for name, data in cases.items():
        sub.custom_kernel(data)
        torch.cuda.synchronize()
        samples = [elapsed(lambda data=data: sub.custom_kernel(data)) for _ in range(7)]
        result["cases"][name] = {
            "parent_samples_ms": samples,
            "parent_median_ms": statistics.median(samples),
            "nested": nested(data),
        }
        print(name, json.dumps(result["cases"][name]), flush=True)
    path = ROOT / "results/e910_shared_n1024_profile_c3be9baf.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
