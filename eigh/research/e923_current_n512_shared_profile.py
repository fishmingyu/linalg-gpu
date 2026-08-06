"""E923: current-source nested profile for the three large n512 parents."""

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
CASES = {
    "dense512": (640, 512, 2, 1029, "dense"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "lapack512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
}
NAMES = (
    "_e083_dense512",
    "_e083_dense512_impl",
    "mixed_qr_active",
    "_e083_split320",
    "_e083_split320_impl",
    "_e107_eigh160",
    "_tensor_wy_backtransform_saved_",
    "_e159_dense512_merge",
    "_rankdef_eigh_512_guarded",
    "_rankdef_cqr128",
    "_rankdef_householder_complement",
    "_rankdef_positive384_fast",
    "_rankdef_positive384_root_split_one_sided",
    "_rankdef_positive192_child_split_one_sided",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_rankdef_small_active_complete",
    "_e204_rankdef_n96_eigh",
    "_e204_certify_rankdef512_output",
    "_lapack_even_eigh_512",
    "lapack_even_guarded",
    "lapack_even_manual",
    "reuse_zero_root_split",
    "_lapack_active256_complete",
    "_lapack_even_child_one_sided256",
    "_lapack_child_cqr128",
    "_lapack_child_active128_complete",
    "_e196_lapack_n128_leaf_eigh",
    "_lapack_rr96_select_pack",
    "_lapack_rr96_rotate_order",
)


def make_data(spec):
    batch, n, cond, seed, case = spec
    return generate_input(batch, n, cond, benchmark_input_seed(seed), case)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def profile(data):
    originals = {}
    records = []
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            local_depth = depth["value"]
            local_sequence = sequence["value"]
            sequence["value"] += 1
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            depth["value"] += 1
            begin.record(); output = __original(*args, **kwargs); end.record()
            depth["value"] -= 1
            records.append((local_sequence, local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    rows = [
        {
            "sequence": sequence,
            "depth": local_depth,
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for sequence, local_depth, name, shape, begin, end in sorted(records)
    ]
    return output, rows


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    results = {}
    for name, spec in CASES.items():
        data = make_data(spec)
        sub.custom_kernel(data); torch.cuda.synchronize()
        output, calls = profile(data)
        samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(9)]
        row = {
            "checker": list(check_implementation(data, output)),
            "parent_median_ms": statistics.median(samples),
            "parent_samples_ms": samples,
            "calls": calls,
        }
        results[name] = row
        print(name, row, flush=True)
    result = {
        "experiment": "E923 current E912 n512 shared parent profile",
        "submission_sha256": digest,
        "results": results,
    }
    suffix = digest[:8]
    path = ROOT / f"results/e923_current_n512_shared_profile_{suffix}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
