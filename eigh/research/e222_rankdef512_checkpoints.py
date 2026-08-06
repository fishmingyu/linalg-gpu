"""Checkpoint ablations for the homogeneous rankdef512 parent."""

from __future__ import annotations

import inspect

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


def _make_root():
    source = inspect.getsource(sub._rankdef_positive384_root_split_one_sided)
    source = source.replace(
        "def _rankdef_positive384_root_split_one_sided(\n    data: torch.Tensor,\n)",
        "def _research_rankdef_root(\n"
        "    data: torch.Tensor, *, pre_steps: int = 2, final_steps: int = 3,\n"
        ")",
    )
    source = source.replace("for _ in range(2):", "for _ in range(pre_steps):")
    source = source.replace(
        "for iteration in range(3):", "for iteration in range(final_steps):"
    ).replace("if iteration == 2:", "if iteration == final_steps - 1:")
    exec(source, sub.__dict__)
    return sub.__dict__["_research_rankdef_root"]


def _make_child():
    source = inspect.getsource(sub._rankdef_positive192_child_split_one_sided)
    source = source.replace(
        "def _rankdef_positive192_child_split_one_sided(\n    data: torch.Tensor,\n)",
        "def _research_rankdef_child(\n"
        "    data: torch.Tensor, *, cqr_steps: int = 3,\n"
        ")",
    )
    source = source.replace("for _ in range(3):", "for _ in range(cqr_steps):")
    exec(source, sub.__dict__)
    return sub.__dict__["_research_rankdef_child"]


ROOT = _make_root()
CHILD = _make_child()


@torch.no_grad()
def timed(callable_, repeats: int = 7):
    for _ in range(2):
        output = callable_()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = callable_()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    samples.sort()
    return samples[len(samples) // 2], output


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    original_root = sub._rankdef_positive384_root_split_one_sided
    original_child = sub._rankdef_positive192_child_split_one_sided
    variants = (
        ("base", (2, 3), 3),
        ("child2", (2, 3), 2),
        ("child1", (2, 3), 1),
        ("root_pre1", (1, 3), 3),
        ("root_final2", (2, 2), 3),
        ("root_pre1_child2", (1, 3), 2),
        ("root_final2_child2", (2, 2), 2),
    )
    try:
        for name, root_config, child_steps in variants:
            sub._rankdef_positive384_root_split_one_sided = (
                lambda x, c=root_config: ROOT(
                    x, pre_steps=c[0], final_steps=c[1]
                )
            )
            sub._rankdef_positive192_child_split_one_sided = (
                lambda x, c=child_steps: CHILD(x, cqr_steps=c)
            )

            def solve():
                vectors, values = sub._rankdef_eigh_512_guarded(data)
                return sub._e204_certify_rankdef512_output(
                    data, vectors, values
                )

            elapsed, output = timed(solve)
            print(name, f"{elapsed:.6f}", check_implementation(data, output))
    finally:
        sub._rankdef_positive384_root_split_one_sided = original_root
        sub._rankdef_positive192_child_split_one_sided = original_child


if __name__ == "__main__":
    main()
