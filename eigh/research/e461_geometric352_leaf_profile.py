"""Nested event profile of the geometric n352 magnitude leaf."""

from __future__ import annotations

import functools

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e460_geometric352_leaf_alternatives import projected_leaf


NAMES = (
    "_e209_geometric_magnitude_split_n352",
    "_e202_n352_symmetric_sign",
    "_e202_n352_symmetric_square",
    "_e202_n352_cqr176",
    "_e202_n352_child176_eigh",
    "_e185_reduce176_block4_kernel",
    "_e148_solve176_kernel",
    "_tensor_wy_backtransform_saved_",
)


@torch.no_grad()
def main():
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    leaf = projected_leaf(data)
    sub._e209_geometric_magnitude_split_n352(leaf)
    torch.cuda.synchronize()
    records = []
    originals = {}
    depth = 0
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None or not callable(original):
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            nonlocal depth
            local_depth = depth
            depth += 1
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            records.append((local_depth, __name, begin, end))
            depth -= 1
            return output

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    sub._e209_geometric_magnitude_split_n352(leaf)
    end.record()
    end.synchronize()
    print(f"total={begin.elapsed_time(end):.4f}")
    for local_depth, name, start, stop in records:
        print(f"{'  '*local_depth}{name:40s} {start.elapsed_time(stop):.4f}")
    for name, original in originals.items():
        setattr(sub, name, original)


if __name__ == "__main__":
    main()
