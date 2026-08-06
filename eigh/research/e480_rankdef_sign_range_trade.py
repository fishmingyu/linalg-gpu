"""Trade one full sign step for one skinny range application in rankdef512."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_CHILD = sub._rankdef_positive192_child_split_one_sided


def root4_range14():
    source = inspect.getsource(ORIGINAL_ROOT)
    source = source.replace(
        "def _rankdef_positive384_root_split_one_sided(",
        "def e480_root4_range14(", 1,
    )
    source = source.replace("for _ in range(5):", "for _ in range(4):", 1)
    old = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192('''
    new = '''    for iteration in range(4):
        low = operator @ low
        if iteration == 3:
            low = _rankdef_cqr192('''
    if source.count(old) != 1:
        raise RuntimeError("root range loop changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e480_root4_range14"]


def child3_range16():
    source = inspect.getsource(ORIGINAL_CHILD)
    source = source.replace(
        "def _rankdef_positive192_child_split_one_sided(",
        "def e480_child3_range16(", 1,
    )
    source = source.replace("for _ in range(4):", "for _ in range(3):", 1)
    old = '''    for _ in range(2):
        low = _rankdef_cqr96(
            low_operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )'''
    new = '''    low = normalize_columns_(low_operator @ low)
    for _ in range(2):
        low = _rankdef_cqr96(
            low_operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )'''
    if source.count(old) != 1:
        raise RuntimeError("child range loop changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e480_child3_range16"]


ROOT = root4_range14()
CHILD = child3_range16()


@contextmanager
def patched(root, child):
    sub._rankdef_positive384_root_split_one_sided = root
    sub._rankdef_positive192_child_split_one_sided = child
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT
        sub._rankdef_positive192_child_split_one_sided = ORIGINAL_CHILD


def parent(data, root, child):
    with patched(root, child):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    variants = [
        ("production", ORIGINAL_ROOT, ORIGINAL_CHILD),
        ("root_trade", ROOT, ORIGINAL_CHILD),
    ]
    for _, root, child in variants:
        parent(data, root, child)
    torch.cuda.synchronize()
    samples = {name: [] for name, _, _ in variants}
    for repeat in range(16):
        order = variants if repeat % 2 == 0 else reversed(variants)
        for name, root, child in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, root, child)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    baseline = statistics.median(samples["production"])
    for name, root, child in variants:
        output = parent(data, root, child)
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
