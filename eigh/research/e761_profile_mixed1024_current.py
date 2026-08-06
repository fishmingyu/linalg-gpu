"""Nested phase profile for the current SHA335 mixed1024 scheduler.

This is deliberately read-only research instrumentation.  It records events
on the default CUDA stream and restores every monkey-patched symbol before
returning.
"""

from __future__ import annotations

import functools
from collections import Counter

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels


NAMES = (
    "_e094_fused_n1024_route",
    "_mixed_1024_repeated_partitioned",
    "_dense_1024_specialized",
    "mixed_repeated_krylov_eigh",
    "_e549_clustered1024",
    "_e549_owned_exact1024",
    "_e549_native_band32_mask",
    "dense_to_band32",
    "_e549_band32_to_tridiagonal_n1024",
    "_e549_tridiag_solve1024",
    "_e549_sparse_wy1024_replay",
    "dense_panel_backtransform",
)


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed).cpu().tolist()
    counts = Counter(ref._MIXED_PROFILES[index] for index in labels)
    print(f"actual_seed={seed} profile_counts={dict(counts)}", flush=True)

    warm = sub.custom_kernel(data)
    good, message = check_implementation(data, warm)
    print(f"warm_check={good} {message}", flush=True)
    if not good:
        raise RuntimeError(message)
    torch.cuda.synchronize()

    records = []
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = (
                tuple(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            local_depth = depth["value"]
            depth["value"] += 1
            begin.record()
            result = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return result

        setattr(sub, name, wrapped)

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)

    good, message = check_implementation(data, output)
    print(
        f"profile_check={good} {message} total_ms={begin.elapsed_time(end):.6f}",
        flush=True,
    )
    if not good:
        raise RuntimeError(message)
    for local_depth, name, shape, start, stop in records:
        print(
            f"{'  ' * local_depth}{name:38s} shape={str(shape):22s} "
            f"{start.elapsed_time(stop):9.4f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
