"""Robustness and parent gate for the specialized repeated512 width-40 path."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub.mixed_repeated_krylov_eigh


@contextmanager
def candidate_policy():
    sub.mixed_repeated_krylov_eigh = (
        lambda data, **_: ORIGINAL(data, seed_width=40)
    )
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = ORIGINAL


@torch.no_grad()
def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with candidate_policy():
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(a, b, pairs=24):
    for function in (a, b, b, a):
        function()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", a), ("candidate", b))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["production"])
    return {
        "production": statistics.median(samples["production"]),
        "candidate": statistics.median(samples["candidate"]),
        "delta": statistics.median(deltas),
        "faster": sum(delta < 0 for delta in deltas),
        "samples": samples,
    }


@torch.no_grad()
def main():
    failures = []
    for index in range(24):
        seed = benchmark_input_seed(770001) + 104729 * index
        data = generate_input(640, 512, 2, seed, "mixed")
        repeated = sub.mixed_profile_masks(data)["repeated"]
        local = data[repeated].contiguous()
        output = ORIGINAL(local, seed_width=40)
        good, message = check_implementation(local, output)
        if not good:
            failures.append((seed, message))
            print(f"FAIL seed={seed} count={local.shape[0]} {message}")
        elif index % 4 == 0:
            print(
                f"progress={index + 1}/24 seed={seed} "
                f"count={local.shape[0]} {message}",
                flush=True,
            )
    print(f"subgroup_passed={24 - len(failures)}/24", flush=True)

    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    result = paired(
        lambda: parent(data, False),
        lambda: parent(data, True),
    )
    output = parent(data, True)
    print(f"parent={result}", flush=True)
    print(f"parent_check={check_implementation(data, output)}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
