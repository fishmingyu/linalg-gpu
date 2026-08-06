"""Helpers for reproducing evaluator benchmark inputs in research scripts."""

from __future__ import annotations


EVALUATOR_SEED_STEP = 42


def benchmark_input_seed(declared_seed: int, index: int = 0) -> int:
    """Return the evaluator seed for a zero-based input in a benchmark batch.

    ``eval._make_data_batch`` increments the declared seed before every input,
    so the first timed/correctness input is ``declared_seed + 42``.
    """

    if index < 0:
        raise ValueError("benchmark input index must be non-negative")
    return declared_seed + EVALUATOR_SEED_STEP * (index + 1)
