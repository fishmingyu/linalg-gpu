"""Retain only the top-40 lowrank certificate window."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
ORIGINAL = sub._e212_mixed_lowrank512


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank512(",
        "def e644_lowrank_top40(", 1,
    )
    old = '''            windows=(
                (1, 4, -8, 8),
                (7, 16, -4, 4),
                (5, 8, -8, 8),
                (13, 16, -4, 4),
                (1, 1, -40, 0),
            ),'''
    new = '''            windows=((1, 1, -40, 0),),'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank window source changed")
    namespace = {}
    exec(source.replace(old, new, 1), sub.__dict__, namespace)
    return namespace["e644_lowrank_top40"]


CANDIDATE = build_candidate()


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e212_mixed_lowrank512 = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def timed(function, repeats=12):
    function(); torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


def paired(data: torch.Tensor, pairs=32):
    parent(data, False); parent(data, True); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent(data, enabled)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (new if enabled else old).append(value)
            local[enabled] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    local = actual[sub.mixed_profile_masks(actual)["lowrank"]].contiguous()
    for enabled, fn in ((False, ORIGINAL), (True, CANDIDATE)):
        median, samples = timed(lambda f=fn: f(local))
        output = fn(local)
        print(
            f"candidate={enabled} median={median:.6f} samples={samples} "
            f"check={check_implementation(local, output)}", flush=True,
        )
    seeds = [
        benchmark_input_seed(_combine(770001, value))
        for value in (17, 5907, 99173, 20260703)
    ] + [770043 + 104729 * index for index in range(1, 13)]
    all_good = True
    for index, seed in enumerate(seeds):
        data = generate_input(640, 512, 2, seed, "mixed")
        local = data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
        stage_check = check_implementation(local, CANDIDATE(local))
        parent_check = check_implementation(data, parent(data, True))
        all_good &= bool(stage_check[0] and parent_check[0])
        print(
            f"seed_index={index} seed={seed} stage={stage_check} "
            f"parent={parent_check}", flush=True,
        )
    if all_good:
        print(f"parent_paired={paired(actual)}", flush=True)


if __name__ == "__main__":
    main()
