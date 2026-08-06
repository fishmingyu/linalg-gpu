"""Algorithmic ablations for the mixed512 rank-384 positive profile."""

from __future__ import annotations

import inspect

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


def _make_root_variant():
    source = inspect.getsource(sub._e212_mixed_lowrank_root_split)
    source = source.replace(
        "def _e212_mixed_lowrank_root_split(\n    data: torch.Tensor,\n)",
        "def _research_lowrank_root_split(\n"
        "    data: torch.Tensor, *, sign_steps: int = 6,\n"
        "    normalize_steps: int = 2, final_steps: int = 3,\n"
        ")",
    )
    source = source.replace("for _ in range(6):", "for _ in range(sign_steps):")
    source = source.replace(
        "for _ in range(2):\n        low = normalize_columns_(operator @ low)",
        "for _ in range(normalize_steps):\n"
        "        low = normalize_columns_(operator @ low)",
    )
    source = source.replace(
        "for iteration in range(3):", "for iteration in range(final_steps):"
    ).replace("if iteration == 2:", "if iteration == final_steps - 1:")
    exec(source, sub.__dict__)
    return sub.__dict__["_research_lowrank_root_split"]


def _make_child_variant():
    source = inspect.getsource(sub._e212_mixed_lowrank_child_split)
    source = source.replace(
        "def _e212_mixed_lowrank_child_split(\n    data: torch.Tensor,\n)",
        "def _research_lowrank_child_split(\n"
        "    data: torch.Tensor, *, sign_steps: int = 5,\n"
        "    operator_squarings: int = 2, cqr_steps: int = 3,\n"
        ")",
    )
    source = source.replace("for _ in range(5):", "for _ in range(sign_steps):")
    source = source.replace(
        "operator = operator @ operator\n    operator = operator @ operator",
        "for _ in range(operator_squarings):\n"
        "        operator = operator @ operator",
    )
    source = source.replace("for _ in range(3):", "for _ in range(cqr_steps):")
    exec(source, sub.__dict__)
    return sub.__dict__["_research_lowrank_child_split"]


ROOT = _make_root_variant()
CHILD = _make_child_variant()


@torch.no_grad()
def median_time(callable_, repeats: int = 7):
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
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    data = data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
    original_root = sub._e212_mixed_lowrank_root_split
    original_child = sub._e212_mixed_lowrank_child_split
    variants = (
        ("base", (6, 2, 3), (5, 2, 3)),
        ("root_sign5", (5, 2, 3), (5, 2, 3)),
        ("root_norm1", (6, 1, 3), (5, 2, 3)),
        ("root_final2", (6, 2, 2), (5, 2, 3)),
        ("child_sign4", (6, 2, 3), (4, 2, 3)),
        ("child_square1", (6, 2, 3), (5, 1, 3)),
        ("child_cqr2", (6, 2, 3), (5, 2, 2)),
        ("child_sign4_cqr2", (6, 2, 3), (4, 2, 2)),
        ("root_sign5_child_sign4", (5, 2, 3), (4, 2, 3)),
        ("root_final2_child_cqr2", (6, 2, 2), (5, 2, 2)),
    )
    try:
        for name, root_config, child_config in variants:
            sub._e212_mixed_lowrank_root_split = lambda x, c=root_config: ROOT(
                x,
                sign_steps=c[0],
                normalize_steps=c[1],
                final_steps=c[2],
            )
            sub._e212_mixed_lowrank_child_split = lambda x, c=child_config: CHILD(
                x,
                sign_steps=c[0],
                operator_squarings=c[1],
                cqr_steps=c[2],
            )
            elapsed, output = median_time(
                lambda: sub._e212_mixed_lowrank512(data)
            )
            print(name, f"{elapsed:.6f}", check_implementation(data, output))
    finally:
        sub._e212_mixed_lowrank_root_split = original_root
        sub._e212_mixed_lowrank_child_split = original_child


if __name__ == "__main__":
    main()
