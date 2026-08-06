"""E855 current-source dense1024 nested layer profile."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e855_dense1024_quintic as exp
from reference import check_implementation


sub = exp.sub
OUTPUT = ROOT / "results/e855_dense1024_layer_profile.json"
NAMES = (
    "_dense_1024_specialized",
    "dense512_manual_eigh",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "compact_wy_orthogonalize_1024x384",
    "mixed_qr_active",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e507_dense1024_leaf_eigh_skip_newton",
    "_certify_eigh_output",
)


@torch.no_grad()
def main():
    start = exp.environment("e855_layer_start")
    data = exp.matrix_for()
    exp.parent(data, "production")
    torch.cuda.synchronize()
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
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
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
    result = {
        "experiment": "E855 dense1024 current parent layer profile",
        "environment_start": start,
        "checker": list(check_implementation(data, output)),
        "calls": calls,
        "environment_finish": exp.environment("e855_layer_finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
