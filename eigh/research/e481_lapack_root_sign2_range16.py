"""LAPACK-even root: trade sign3/P^12 for sign2/P^16 at fixed CQR count."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub.reuse_zero_root_split


def make_range16():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def reuse_zero_root_split(", "def e481_reuse_zero_root_range16(", 1
    )
    source = source.replace("range_steps = 3", "range_steps = 4", 1)
    old = '''            if iteration + 1 == range_steps:
                # Complete QR supplies both the final low factorization and
                # its exact orthogonal complement.
                pass
            else:
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )'''
    new = '''            if iteration + 1 == range_steps:
                # Complete QR supplies both the final low factorization and
                # its exact orthogonal complement.
                pass
            elif iteration == 1:
                low = cholesky_fn(
                    low, passes=1, ridge=1e-6, inverse_precision="high"
                )
            else:
                normalize_fn(low)'''
    if source.count(old) != 1:
        raise RuntimeError("root special range loop changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e481_reuse_zero_root_range16"]


RANGE16 = make_range16()


def candidate(gain):
    def function(matrix, **kwargs):
        kwargs["reuse_sign_iterations"] = 2
        kwargs["center_gain"] = gain
        # The production caller supplies a no-op normalize function, which is
        # exactly what the added well-conditioned P^4 application needs.
        return RANGE16(matrix, **kwargs)
    return function


@contextmanager
def patched(function):
    sub.reuse_zero_root_split = function
    try:
        yield
    finally:
        sub.reuse_zero_root_split = ORIGINAL


def parent(data, function=None):
    if function is None:
        return sub.custom_kernel(data)
    with patched(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    variants = [("production", None)] + [
        (f"gain{gain}", candidate(gain))
        for gain in (1.7, 1.875, 2.0, 2.2, 2.5)
    ]
    valid = []
    for name, function in variants:
        try:
            parent(data, function)
            valid.append((name, function))
        except Exception as error:
            torch.cuda.synchronize()
            print(f"warm {name} ERROR {type(error).__name__}: {error}", flush=True)
    torch.cuda.synchronize()
    samples = {name: [] for name, _ in valid}
    for repeat in range(12):
        order = valid if repeat % 2 == 0 else reversed(valid)
        for name, function in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, function)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    baseline = statistics.median(samples["production"])
    for name, function in valid:
        output = parent(data, function)
        check16 = check_implementation(
            data[:16], (output[0][:16], output[1][:16])
        )
        median = statistics.median(samples[name])
        print(
            f"{name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check16={check16}", flush=True,
        )


if __name__ == "__main__":
    main()
