"""Perfect-deletion parent bounds for E843 dense2048 recursion layers.

For one fixed scored input, capture each layer's correct output, then return
that output from a patched parent call.  This is not an implementation; it is
an optimistic upper bound that preserves all downstream work and PDL overlap.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import statistics

import torch

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e846_dense2048_recursive_profile as profile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e846_dense2048_parent_skip_bounds.json"
sub = profile.sub
PAIRS = 10


ORIGINALS = {
    "split": sub.spectral_split_fast_cholesky,
    "lanczos": sub.stochastic_lanczos_stats,
    "finish": sub._asymmetric_split_finish,
    "leaf": sub._e503_large_dense_recursive512_leaf,
}
CACHE = {name: {} for name in ORIGINALS}


def shape_key(args):
    return tuple(int(value) for value in args[0].shape)


@contextlib.contextmanager
def patched(mode: str):
    def split(*args, **kwargs):
        key = shape_key(args)
        if mode == "capture":
            output = ORIGINALS["split"](*args, **kwargs)
            CACHE["split"][key] = output
            return output
        selected = {
            "skip_root_split": {(8, 2048, 2048)},
            "skip_child_split": {(16, 1024, 1024)},
            "skip_n512_split": {(32, 512, 512)},
            "skip_root_child_splits": {
                (8, 2048, 2048),
                (16, 1024, 1024),
            },
            "skip_all_splits": {
                (8, 2048, 2048),
                (16, 1024, 1024),
                (32, 512, 512),
            },
        }.get(mode, set())
        return CACHE["split"][key] if key in selected else ORIGINALS["split"](*args, **kwargs)

    def lanczos(*args, **kwargs):
        key = shape_key(args)
        if mode == "capture":
            output = ORIGINALS["lanczos"](*args, **kwargs)
            CACHE["lanczos"][key] = output
            return output
        selected = {
            "skip_root_lanczos": {(8, 2048, 2048)},
            "skip_child_lanczos": {(16, 1024, 1024)},
            "skip_n512_lanczos": {(32, 512, 512)},
            "skip_child_n512_lanczos": {
                (16, 1024, 1024),
                (32, 512, 512),
            },
            "skip_all_lanczos": {
                (8, 2048, 2048),
                (16, 1024, 1024),
                (32, 512, 512),
            },
        }.get(mode, set())
        if key in selected:
            return CACHE["lanczos"][key]
        return ORIGINALS["lanczos"](*args, **kwargs)

    def finish(*args, **kwargs):
        key = shape_key(args)
        if mode == "capture":
            output = ORIGINALS["finish"](*args, **kwargs)
            CACHE["finish"][key] = output
            return output
        selected = {
            "skip_root_finish": {(8, 2048, 2048)},
            "skip_child_finish": {(16, 1024, 1024)},
            "skip_n512_finish": {(32, 512, 512)},
            "skip_root_child_finishes": {
                (8, 2048, 2048),
                (16, 1024, 1024),
            },
            "skip_all_finishes": {
                (8, 2048, 2048),
                (16, 1024, 1024),
                (32, 512, 512),
            },
        }.get(mode, set())
        return CACHE["finish"][key] if key in selected else ORIGINALS["finish"](*args, **kwargs)

    def leaf(*args, **kwargs):
        key = shape_key(args)
        if mode == "capture":
            output = ORIGINALS["leaf"](*args, **kwargs)
            CACHE["leaf"][key] = output
            return output
        if mode == "skip_complete_n512_leaf":
            return CACHE["leaf"][key]
        return ORIGINALS["leaf"](*args, **kwargs)

    sub.spectral_split_fast_cholesky = split
    sub.stochastic_lanczos_stats = lanczos
    sub._asymmetric_split_finish = finish
    sub._e503_large_dense_recursive512_leaf = leaf
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINALS["split"]
        sub.stochastic_lanczos_stats = ORIGINALS["lanczos"]
        sub._asymmetric_split_finish = ORIGINALS["finish"]
        sub._e503_large_dense_recursive512_leaf = ORIGINALS["leaf"]


@torch.no_grad()
def run(data, mode: str):
    with patched(mode):
        return sub.custom_kernel(data)


def paired(data, mode):
    baseline = lambda: sub.custom_kernel(data)
    candidate = lambda: run(data, mode)
    for function in (baseline, candidate) * 3:
        output = function()
        del output
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(PAIRS):
        values = [
            profile.elapsed(baseline),
            profile.elapsed(candidate),
            profile.elapsed(candidate),
            profile.elapsed(baseline),
        ]
        old = 0.5 * (values[0] + values[3])
        new = 0.5 * (values[1] + values[2])
        old_samples.append(old)
        new_samples.append(new)
        savings.append(old - new)
        print(mode, index, values, savings[-1], flush=True)
    return {
        "baseline_median_ms": statistics.median(old_samples),
        "perfect_skip_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "positive_pairs": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    start = profile.environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    captured = run(data, "capture")
    checker = list(check_implementation(data, captured))
    if not checker[0]:
        raise RuntimeError(checker[1])
    expected_shapes = {
        (8, 2048, 2048),
        (16, 1024, 1024),
        (32, 512, 512),
    }
    if set(CACHE["split"]) != expected_shapes:
        raise RuntimeError(f"unexpected split cache {set(CACHE['split'])}")
    modes = (
        "skip_all_lanczos",
        "skip_root_finish",
        "skip_child_finish",
        "skip_n512_finish",
        "skip_root_child_finishes",
        "skip_all_finishes",
        "skip_root_split",
        "skip_child_split",
        "skip_n512_split",
        "skip_root_child_splits",
        "skip_all_splits",
        "skip_complete_n512_leaf",
        "skip_root_lanczos",
        "skip_child_lanczos",
        "skip_n512_lanczos",
        "skip_child_n512_lanczos",
    )
    bounds = {mode: paired(data, mode) for mode in modes}
    result = {
        "experiment": "E846 dense2048 parent-context perfect deletion bounds",
        "source_sha256": profile.EXPECTED_HASH,
        "device": start,
        "checker": checker,
        "method": "cache correct same-input layer output and preserve all downstream parent work",
        "gate_ms": profile.SAVING_GATE_MS,
        "bounds": bounds,
        "gate_passes": {
            mode: row["paired_saving_median_ms"] >= profile.SAVING_GATE_MS
            for mode, row in bounds.items()
        },
        "submission_modified": False,
        "environment_finish": profile.environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
