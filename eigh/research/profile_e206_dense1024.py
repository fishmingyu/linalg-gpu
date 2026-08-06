"""Nested CUDA-event profile for the frozen E205 dense1024 route."""

from __future__ import annotations

import functools

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


NAMES = (
    "_e094_fused_n1024_route",
    "_dense_1024_specialized",
    "dense512_manual_eigh",
    "spectral_split_fast_cholesky",
    "_e189_fused_n1024_lanczos3",
    "_e192_fused_n512_lanczos5",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e084_factor512",
    "_e084_solve512",
    "_e084_potrf256_strided",
    "_e084_trsm256_tensor_strided",
    "_dense1024_leaf_eigh",
    "dense_to_band32",
    "band32_to_tridiagonal",
    "_dense1024_tridiag_twisted256",
    "band32_backtransform_n256",
    "dense_panel_backtransform",
    "_certify_eigh_output",
)


@torch.no_grad()
def main() -> None:
    declared_seed = 75342
    actual_seed = benchmark_input_seed(declared_seed)
    data = generate_input(60, 1024, 2, actual_seed)
    sub.custom_kernel(data)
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
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = tuple(args[0].shape) if args and hasattr(args[0], "shape") else None
            local_depth = depth["value"]
            depth["value"] += 1
            start.record()
            result = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, start, end))
            return result

        setattr(sub, name, wrapped)

    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = sub.custom_kernel(data)
    end.record()
    end.synchronize()
    good, message = check_implementation(data, output)
    print(
        f"declared_seed={declared_seed} actual_seed={actual_seed} "
        f"total_ms={begin.elapsed_time(end):.6f} correct={good} {message}"
    )
    for local_depth, name, shape, start, stop in records:
        print(
            f"{'  ' * local_depth}{name:40s} shape={str(shape):24s} "
            f"{start.elapsed_time(stop):9.4f} ms"
        )

    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
