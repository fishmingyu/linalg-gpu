"""Screen root/child sign-iteration budgets for mixed512 lowrank."""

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
EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_ROOT = sub._e212_mixed_lowrank_root_split
ORIGINAL_CHILD = sub._e212_mixed_lowrank_child_split


def derive(function, old: str, new: str):
    source = inspect.getsource(function)
    if source.count(old) != 1:
        raise RuntimeError(f"source anchor changed: {old}")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[function.__name__]


ROOT5 = derive(ORIGINAL_ROOT, "for _ in range(6):", "for _ in range(5):")
CHILD4 = derive(ORIGINAL_CHILD, "for _ in range(5):", "for _ in range(4):")


@contextlib.contextmanager
def schedule(config: tuple[int, int]):
    sub._e212_mixed_lowrank_root_split = ROOT5 if config[0] == 5 else ORIGINAL_ROOT
    sub._e212_mixed_lowrank_child_split = CHILD4 if config[1] == 4 else ORIGINAL_CHILD
    try:
        yield
    finally:
        sub._e212_mixed_lowrank_root_split = ORIGINAL_ROOT
        sub._e212_mixed_lowrank_child_split = ORIGINAL_CHILD


def lowrank(data: torch.Tensor, config):
    with schedule(config):
        return ORIGINAL_LOW(data)


@contextlib.contextmanager
def patched_parent(config):
    sub._e212_mixed_lowrank512 = lambda data: lowrank(data, config)
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


def parent(data: torch.Tensor, config):
    if config == (6, 5):
        return sub.custom_kernel(data)
    with patched_parent(config):
        return sub.custom_kernel(data)


def timed(function, repeats=10):
    function(); torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


def paired(data: torch.Tensor, config, pairs=32):
    production = (6, 5)
    parent(data, production); parent(data, config); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (production, config) if pair % 2 == 0 else (config, production)
        local = {}
        for selected in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent(data, selected)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (old if selected == production else new).append(value)
            local[selected] = value
            del output
        savings.append(local[production] - local[config])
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
    passing = []
    for config in ((6, 5), (5, 5), (6, 4), (5, 4)):
        median, samples = timed(lambda c=config: lowrank(local, c))
        output = lowrank(local, config)
        check = check_implementation(local, output)
        print(
            f"config={config} median={median:.6f} samples={samples} "
            f"check={check}", flush=True,
        )
        if config != (6, 5) and median < 20.0 and check[0]:
            passing.append(config)
    for config in passing:
        good = True
        for global_seed in (17, 5907, 99173, 20260703):
            declared = _combine(770001, global_seed)
            data = generate_input(
                640, 512, 2, benchmark_input_seed(declared), "mixed"
            )
            check = check_implementation(data, parent(data, config))
            good &= bool(check[0])
            print(f"config={config} rotation={global_seed} check={check}", flush=True)
        if good:
            print(f"config={config} parent_paired={paired(actual, config)}", flush=True)


if __name__ == "__main__":
    main()
