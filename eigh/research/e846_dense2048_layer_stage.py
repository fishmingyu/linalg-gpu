"""E846 standalone timings for the three dependent dense2048 recursion layers."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e846_dense2048_recursive_profile as profile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e846_dense2048_layer_stage.json"
sub = profile.sub


@torch.no_grad()
def capture(data):
    originals = {
        name: getattr(sub, name)
        for name in (
            "spectral_split_fast_cholesky",
            "stochastic_lanczos_stats",
            "_asymmetric_split_finish",
            "_e503_large_dense_recursive512_leaf",
        )
    }
    calls = {name: [] for name in originals}
    try:
        for name, original in originals.items():
            def wrapped(*args, __name=name, __original=original, **kwargs):
                calls[__name].append((args, kwargs))
                return __original(*args, **kwargs)
            setattr(sub, name, wrapped)
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return output, originals, calls


def timed_calls(original, calls, repeats):
    rows = []
    for index, (args, kwargs) in enumerate(calls):
        shape = list(args[0].shape)
        timing = profile.timing(lambda: original(*args, **kwargs), repeats)
        rows.append({"index": index, "shape": shape, "timing": timing})
    return rows


@torch.no_grad()
def main():
    start = profile.environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    output, originals, calls = capture(data)
    checker = list(check_implementation(data, output))
    if not checker[0]:
        raise RuntimeError(checker[1])

    split_rows = timed_calls(
        originals["spectral_split_fast_cholesky"],
        calls["spectral_split_fast_cholesky"],
        7,
    )
    lanczos_rows = timed_calls(
        originals["stochastic_lanczos_stats"],
        calls["stochastic_lanczos_stats"],
        7,
    )
    finish_rows = timed_calls(
        originals["_asymmetric_split_finish"],
        calls["_asymmetric_split_finish"],
        7,
    )
    leaf_args, leaf_kwargs = calls["_e503_large_dense_recursive512_leaf"][0]
    leaf = leaf_args[0]
    recursive = profile.timing(
        lambda: originals["_e503_large_dense_recursive512_leaf"](
            *leaf_args, **leaf_kwargs
        ),
        11,
    )
    existing_direct = profile.timing(
        lambda: sub._large_dense_owned_exact512_no_repair(leaf), 11
    )
    library_direct = profile.timing(lambda: torch.linalg.eigh(leaf), 7)
    direct_rows = {
        "recursive": recursive,
        "existing_direct": existing_direct,
        "library_direct": library_direct,
        "existing_direct_saving_ms": (
            recursive["median_ms"] - existing_direct["median_ms"]
        ),
        "library_direct_saving_ms": (
            recursive["median_ms"] - library_direct["median_ms"]
        ),
    }
    result = {
        "experiment": "E846 dense2048 dependent layer standalone timing",
        "source_sha256": profile.EXPECTED_HASH,
        "device": start,
        "checker": checker,
        "split_calls": split_rows,
        "lanczos_calls": lanczos_rows,
        "range_finish_calls": finish_rows,
        "direct_fixed_n512": direct_rows,
        "gate_ms": profile.SAVING_GATE_MS,
        "decisions": {
            "existing_direct_passes": direct_rows["existing_direct_saving_ms"]
            >= profile.SAVING_GATE_MS,
            "library_direct_passes": direct_rows["library_direct_saving_ms"]
            >= profile.SAVING_GATE_MS,
            "same_shape_batching": "already one call at each shape",
            "root_child_dependency": "child input is unavailable until root split emits transformed diagonal blocks",
        },
        "submission_modified": False,
        "environment_finish": profile.environment("finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
