"""Profile production versus E635 identity-seed-elision split calls."""

from __future__ import annotations

import contextlib
import hashlib

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e635_dense1024_identity_seed_elision import (
    EXPECTED_HASH,
    candidate_finish,
)


@contextlib.contextmanager
def raw_certificate():
    original = sub._certify_eigh_output
    sub._certify_eigh_output = (
        lambda data, vectors, values, *args, **kwargs: (vectors, values)
    )
    try:
        yield
    finally:
        sub._certify_eigh_output = original


@torch.no_grad()
def profile(matrix: torch.Tensor, candidate: bool):
    original = sub._asymmetric_split_finish
    records = []
    target = candidate_finish if candidate else original

    def wrapped(*args, **kwargs):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = target(*args, **kwargs)
        end.record()
        records.append((tuple(args[0].shape), begin, end))
        return output

    sub._asymmetric_split_finish = wrapped
    try:
        with raw_certificate():
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            output = sub.custom_kernel(matrix)
            end.record()
            end.synchronize()
            total = begin.elapsed_time(end)
    finally:
        sub._asymmetric_split_finish = original
    return output, total, [
        {"shape": shape, "elapsed_ms": begin.elapsed_time(end)}
        for shape, begin, end in records
    ]


@torch.no_grad()
def main():
    digest = hashlib.sha256(open("submission.py", "rb").read()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    matrix = generate_input(
        60, 1024, 2, benchmark_input_seed(75342), "dense"
    )
    for candidate in (False, True, False, True):
        output, total, records = profile(matrix, candidate)
        torch.cuda.synchronize()
        print(
            {
                "candidate": candidate,
                "total_ms": total,
                "split_calls": records,
                "checker": check_implementation(matrix, output),
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
