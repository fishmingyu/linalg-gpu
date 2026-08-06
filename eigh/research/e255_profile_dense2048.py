"""CUDA-event phase profile for the current dense2048 route."""

from __future__ import annotations

import functools

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


NAMES = (
    "spectral_split_fast_cholesky",
    "cholesky_orthonormalize",
    "_e084_cholesky_orthonormalize512",
    "_large_dense_owned_exact512_no_repair",
    "dense_to_band32",
    "_e214_band32_to_tridiagonal_n512",
    "_e095_band32_backtransform",
    "dense_panel_backtransform",
)


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(224466)
    data = generate_input(8, 2048, 1, seed, "dense")
    sub.custom_kernel(data)
    torch.cuda.synchronize()

    records = []
    originals = {}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = __original(*args, **kwargs)
            end.record()
            shape = tuple(args[0].shape) if args and isinstance(args[0], torch.Tensor) else ()
            records.append((__name, shape, start, end))
            return result

        setattr(sub, name, wrapped)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = sub.custom_kernel(data)
    end.record()
    end.synchronize()
    good, message = check_implementation(data, output)
    print(f"total_ms={start.elapsed_time(end):.6f} correct={good} {message}")
    for index, (name, shape, begin, finish) in enumerate(records):
        print(
            f"{index:02d} {name:42s} shape={str(shape):22s} "
            f"ms={begin.elapsed_time(finish):.6f}"
        )

    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
