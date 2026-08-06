"""Compare the current global probes with split-window-only certification."""

from __future__ import annotations

import argparse

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


SEEDS = (
    17,
    5907,
    99173,
    20260703,
    9876543,
    42424242,
    1234567,
    31415926,
    27182818,
    8675309,
    111111,
    222222,
    333333,
    444444,
    555555,
    666666,
)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", type=int, required=True)
    parser.add_argument("--batch", type=int, default=60)
    args = parser.parse_args()
    mismatches = 0
    unsafe = 0
    for seed in SEEDS:
        matrix = generate_input(
            args.batch,
            1024,
            args.cond,
            benchmark_input_seed(seed),
            "nearrank",
        )
        q, values = sub._nearrank1024_eigh(
            matrix,
            low_precision_projector=False,
            low_precision_sign=True,
        )
        common = dict(
            windows=((1, 4, -4, 4),),
            adaptive_gap_count=8,
            eigen_margin=0.82,
            residual_probe_threshold=5.0e-3,
        )
        with_probes = sub._certify_eigh_output(
            matrix,
            q,
            values,
            residual_probe_count=16,
            **common,
        )
        windows_only = sub._certify_eigh_output(
            matrix,
            q,
            values,
            residual_probe_count=0,
            **common,
        )
        torch.cuda.synchronize()
        safe16 = with_probes[0].data_ptr() == q.data_ptr()
        safe0 = windows_only[0].data_ptr() == q.data_ptr()
        raw = None
        if safe16 != safe0:
            mismatches += 1
            raw = check_implementation(matrix, (q, values))
            if safe0 and not raw[0]:
                unsafe += 1
        print(
            f"cond={args.cond} seed={seed} safe16={safe16} "
            f"safe0={safe0} raw={raw}",
            flush=True,
        )
    print(
        f"summary cond={args.cond} mismatches={mismatches} unsafe={unsafe}",
        flush=True,
    )


if __name__ == "__main__":
    main()

