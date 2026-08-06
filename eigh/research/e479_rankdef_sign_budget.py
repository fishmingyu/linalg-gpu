"""Rankdef512 root/child FP16 matrix-sign budget A/B."""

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


def make_variant(function, old_steps, new_steps, suffix):
    source = inspect.getsource(function)
    old_name = function.__name__
    new_name = f"{old_name}_{suffix}"
    source = source.replace(f"def {old_name}(", f"def {new_name}(", 1)
    target = f"for _ in range({old_steps}):"
    if source.count(target) != 1:
        raise RuntimeError(f"unexpected {old_name} sign loop")
    source = source.replace(target, f"for _ in range({new_steps}):", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[new_name]


ROOT4 = make_variant(ORIGINAL_ROOT, 5, 4, "sign4")
CHILD3 = make_variant(ORIGINAL_CHILD, 4, 3, "sign3")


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
        ("root4", ROOT4, ORIGINAL_CHILD),
        ("child3", ORIGINAL_ROOT, CHILD3),
        ("both", ROOT4, CHILD3),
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
