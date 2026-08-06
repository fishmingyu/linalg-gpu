"""Ablate redundant intermediate CQR checkpoints in mixed512 lowrank."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_CQR192 = sub._rankdef_cqr192
ORIGINAL_CQR96 = sub._rankdef_cqr96


@contextlib.contextmanager
def schedule(enabled: bool):
    if not enabled:
        yield
        return
    count192 = 0
    count96 = 0

    def cqr192(matrix, **kwargs):
        nonlocal count192
        call = count192
        count192 += 1
        return (
            sub.normalize_columns_(matrix)
            if call == 1 else ORIGINAL_CQR192(matrix, **kwargs)
        )

    def cqr96(matrix, **kwargs):
        nonlocal count96
        call = count96
        count96 += 1
        return (
            sub.normalize_columns_(matrix)
            if call < 2 else ORIGINAL_CQR96(matrix, **kwargs)
        )

    sub._rankdef_cqr192 = cqr192
    sub._rankdef_cqr96 = cqr96
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR192
        sub._rankdef_cqr96 = ORIGINAL_CQR96


def lowrank(data: torch.Tensor, enabled: bool):
    with schedule(enabled):
        return ORIGINAL_LOW(data)


@contextlib.contextmanager
def schedule_config(root_skips: tuple[int, ...], child_skips: tuple[int, ...]):
    count192 = 0
    count96 = 0

    def cqr192(matrix, **kwargs):
        nonlocal count192
        call = count192; count192 += 1
        return (
            sub.normalize_columns_(matrix)
            if call in root_skips else ORIGINAL_CQR192(matrix, **kwargs)
        )

    def cqr96(matrix, **kwargs):
        nonlocal count96
        call = count96; count96 += 1
        return (
            sub.normalize_columns_(matrix)
            if call in child_skips else ORIGINAL_CQR96(matrix, **kwargs)
        )

    sub._rankdef_cqr192 = cqr192
    sub._rankdef_cqr96 = cqr96
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL_CQR192
        sub._rankdef_cqr96 = ORIGINAL_CQR96


def lowrank_config(data: torch.Tensor, config):
    with schedule_config(*config):
        return ORIGINAL_LOW(data)


@torch.no_grad()
def screen_configs():
    actual = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    local = actual[sub.mixed_profile_masks(actual)["lowrank"]].contiguous()
    configs = (
        ((), ()),
        ((1,), ()),
        ((), (0,)),
        ((), (1,)),
        ((), (0, 1)),
        ((1,), (0,)),
        ((1,), (1,)),
    )
    for config in configs:
        median, samples = timed(lambda c=config: lowrank_config(local, c), 8)
        output = lowrank_config(local, config)
        print(
            f"config={config} median={median:.6f} samples={samples} "
            f"check={check_implementation(local, output)}", flush=True,
        )


@contextlib.contextmanager
def patched_parent(enabled: bool):
    sub._e212_mixed_lowrank512 = (
        (lambda data: lowrank(data, True)) if enabled else ORIGINAL_LOW
    )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


def parent(data: torch.Tensor, enabled: bool):
    with patched_parent(enabled):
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
    for enabled in (False, True):
        median, samples = timed(lambda e=enabled: lowrank(local, e))
        output = lowrank(local, enabled)
        print(
            f"candidate={enabled} median={median:.6f} samples={samples} "
            f"check={check_implementation(local, output)}", flush=True,
        )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770001, global_seed)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent(data, True)
        print(
            f"rotation={global_seed} check={check_implementation(data, output)}",
            flush=True,
        )
    print(f"parent_paired={paired(actual)}", flush=True)


if __name__ == "__main__":
    main()
