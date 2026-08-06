"""Phase profile the three remaining homogeneous n512 targets on E273.

This is deliberately research-only.  It records events on the default CUDA
queue around selected Python phase boundaries and reports inclusive timings.
Nested phases are therefore expected; the purpose is to rank the next shared
asset, not to produce an additive accounting from every printed row.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


class Recorder:
    def __init__(self) -> None:
        self.events: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = (
            defaultdict(list)
        )

    def wrap(self, name: str, function):
        def measured(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = function(*args, **kwargs)
            end.record()
            self.events[name].append((begin, end))
            return result

        return measured

    def report(self) -> None:
        torch.cuda.synchronize()
        for name in sorted(self.events):
            samples = [a.elapsed_time(b) for a, b in self.events[name]]
            print(
                f"{name:40s} count={len(samples):2d} "
                f"sum_ms={sum(samples):9.4f} "
                f"median_ms={statistics.median(samples):9.4f}",
                flush=True,
            )


@contextmanager
def wrapped_phases(names: tuple[str, ...]):
    recorder = Recorder()
    originals = {}
    try:
        for name in names:
            original = getattr(sub, name)
            originals[name] = original
            setattr(sub, name, recorder.wrap(name, original))
        yield recorder
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)


def timed(function, repeats: int = 5, warmup: int = 2):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def input_for(route: str):
    if route == "dense":
        return generate_input(640, 512, 2, benchmark_input_seed(1029), "dense")
    if route == "rankdef":
        return generate_input(
            640, 512, 0, benchmark_input_seed(770003), "rankdef"
        )
    if route == "lapack":
        return generate_input(
            640,
            512,
            0,
            benchmark_input_seed(780001),
            "lapack_dense_even_spectrum",
        )
    raise ValueError(route)


def phase_names(route: str) -> tuple[str, ...]:
    if route == "dense":
        return (
            "mixed_qr_active",
            "_e083_split320",
            "_e083_checkpoint_orthogonalizer160",
            "_rankdef_householder_complement",
            "_e107_eigh160",
            "_e159_dense512_merge",
        )
    if route == "rankdef":
        return (
            "_rankdef_cqr128",
            "_rankdef_cqr192",
            "_rankdef_cqr96",
            "_rankdef_right_solve128",
            "_rankdef_right_solve192",
            "_rankdef_right_solve96",
            "_rankdef_householder_complement",
            "_rankdef_positive384_root_split_one_sided",
            "_rankdef_positive192_child_split_one_sided",
            "_e204_rankdef_n96_eigh",
            "_rankdef_positive384_fast",
            "_e204_certify_rankdef512_output",
        )
    return (
        "reuse_zero_root_split",
        "_lapack_even_child_one_sided256",
        "_lapack_child_cqr128",
        "_rankdef_right_solve128",
        "_rankdef_householder_complement",
        "_e196_lapack_n128_leaf_eigh",
        "lapack_even_manual",
        "_lapack_even_guarded_fast",
        "_certify_eigh_output",
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("route", choices=("dense", "rankdef", "lapack"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    matrix = input_for(args.route)
    sub.custom_kernel(matrix)
    with wrapped_phases(phase_names(args.route)) as recorder:
        median, samples, output = timed(
            lambda: sub.custom_kernel(matrix), repeats=args.repeats
        )
    good, message = check_implementation(matrix, output)
    print(
        f"route={args.route} parent_median_ms={median:.6f} "
        f"samples={samples} correct={good} {message}",
        flush=True,
    )
    recorder.report()


if __name__ == "__main__":
    main()
