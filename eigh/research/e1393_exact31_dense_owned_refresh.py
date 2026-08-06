"""E1393: re-audit current dense1024 recursion on mixed1024's exact31 rows."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1393_exact31_dense_owned_refresh.json"
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
VARIANTS = {
    "fast": dict(
        low_precision_sign=True,
        leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
        child_complete_qr=True,
    ),
    "fast_ieee_sign": dict(
        low_precision_sign=False,
        leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
        child_complete_qr=True,
    ),
    "robust": dict(
        low_precision_sign=False,
        leaf_eigh_fn=sub._dense1024_leaf_eigh,
        child_complete_qr=False,
    ),
    "robust_low_sign": dict(
        low_precision_sign=True,
        leaf_eigh_fn=sub._dense1024_leaf_eigh,
        child_complete_qr=False,
    ),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def raw_certificate():
    sub._certify_eigh_output = lambda data, vectors, values, *args, **kwargs: (
        vectors, values
    )
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@torch.no_grad()
def exact_input_and_profiles():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    del route_flags
    route = torch.empty((60,), device=data.device, dtype=torch.int32)
    counts = torch.empty((4,), device=data.device, dtype=torch.int32)
    sub._e1240_mixed1024_route_ids_kernel[(1,)](
        stats,
        repeated,
        route,
        counts,
        batch=60,
        STATS_STRIDE=stats.stride(0),
        BLOCK=64,
        num_warps=4,
        num_stages=1,
    )
    torch.cuda.synchronize()
    count_list = [int(value) for value in counts.cpu().tolist()]
    order = torch.argsort(route)
    start = sum(count_list[:3])
    exact_indices = order[start:start + count_list[3]]
    exact = data.index_select(0, exact_indices).contiguous()
    labels = mixed_labels(60, 1024, benchmark_input_seed(770002))
    exact_labels = labels.index_select(0, exact_indices)
    profiles = [ref._MIXED_PROFILES[int(index)] for index in exact_labels.cpu()]
    return exact, profiles, count_list


@torch.no_grad()
def run(exact, config):
    with raw_certificate():
        return sub._dense_1024_specialized(exact, matrix_scale=None, **config)


@torch.no_grad()
def elapsed(exact, config):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = run(exact, config); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, counts = exact_input_and_profiles()
    result = {
        "experiment": "E1393 current dense1024 recursion on exact31",
        "submission_sha256": EXPECTED,
        "route_counts": counts,
        "exact_profiles": profiles,
        "variants": [],
    }
    for name, config in VARIANTS.items():
        try:
            output = run(exact, config)
            complete = list(check_implementation(exact, output))
            groups = []
            for profile in sorted(set(profiles)):
                indices = torch.tensor(
                    [i for i, value in enumerate(profiles) if value == profile],
                    device=exact.device,
                )
                local_data = exact.index_select(0, indices)
                local_output = (
                    output[0].index_select(0, indices),
                    output[1].index_select(0, indices),
                )
                groups.append({
                    "profile": profile,
                    "count": len(indices),
                    "checker": list(check_implementation(local_data, local_output)),
                    "finite": bool(torch.isfinite(local_output[0]).all() and
                                   torch.isfinite(local_output[1]).all()),
                })
            samples = [elapsed(exact, config) for _ in range(7)]
            row = {
                "name": name,
                "complete_checker": complete,
                "profile_checks": groups,
                "timing_median_ms": statistics.median(samples),
                "timing_samples_ms": samples,
                "error": None,
            }
            del output
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "name": name,
                "complete_checker": [False, "exception"],
                "profile_checks": [],
                "timing_median_ms": None,
                "timing_samples_ms": [],
                "error": repr(error),
            }
        result["variants"].append(row)
        print(json.dumps(row, indent=2), flush=True)
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
