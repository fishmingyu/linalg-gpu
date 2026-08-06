"""Self-contained local evaluator with the retained GPU Mode timing semantics."""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import torch

from task import check_implementation, generate_input


@dataclasses.dataclass(frozen=True)
class TestCase:
    args: dict[str, Any]
    spec: str


@dataclasses.dataclass(frozen=True)
class Stats:
    runs: int
    mean: float
    std: float
    err: float
    best: float
    worst: float


_l2_buffer: torch.Tensor | None = None


def _clone(value):
    return value.clone() if isinstance(value, torch.Tensor) else value


def _clear_l2() -> None:
    global _l2_buffer
    device = torch.device("cuda", torch.cuda.current_device())
    if _l2_buffer is None or _l2_buffer.device != device:
        _l2_buffer = torch.empty(256 * 1024 * 1024, device=device, dtype=torch.uint8)
    _l2_buffer.zero_()


def _stats(durations: list[float]) -> Stats:
    runs = len(durations)
    mean = sum(durations) / runs
    variance = sum((value - mean) ** 2 for value in durations)
    std = math.sqrt(variance / (runs - 1)) if runs > 1 else 0.0
    return Stats(runs, mean, std, std / math.sqrt(runs), min(durations), max(durations))


def _run_single_test(test: TestCase) -> tuple[bool, str]:
    from submission import custom_kernel

    data = generate_input(**test.args)
    original = data.clone()
    output = custom_kernel(_clone(data))
    torch.cuda.synchronize()
    if not torch.equal(data, original):
        return False, "custom_kernel modified its input"
    return check_implementation(original, output)


def _input_count(test: TestCase) -> int:
    batch = int(test.args.get("batch", 1))
    n = int(test.args.get("n", 1))
    return max(1, min(50, (256 * 1024 * 1024) // (batch * n * n * 4)))


def _run_single_benchmark(
    test: TestCase, recheck: bool, max_repeats: int, max_time_ns: float
) -> Stats | str:
    from submission import custom_kernel

    args = dict(test.args)
    inputs = []
    for _ in range(_input_count(test)):
        if "seed" in args:
            args["seed"] += 42
        inputs.append(generate_input(**args))
    originals = [data.clone() for data in inputs]
    outputs = [custom_kernel(data.clone()) for data in inputs]
    for data, output in zip(originals, outputs):
        good, message = check_implementation(data, output)
        if not good:
            return message

    durations: list[float] = []
    wall_start = time.perf_counter_ns()
    for iteration in range(max_repeats):
        torch.cuda.synchronize()
        _clear_l2()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        outputs = [custom_kernel(data) for data in inputs]
        end.record()
        torch.cuda.synchronize()
        durations.append(begin.elapsed_time(end) * 1.0e6 / len(inputs))
        if recheck:
            for data, output in zip(originals, outputs):
                good, message = check_implementation(data, output)
                if not good:
                    return message
        elapsed = time.perf_counter_ns() - wall_start
        if iteration >= 2 and elapsed > 1.0e8:
            current = _stats(durations)
            if (
                current.err / current.mean < 0.001
                or current.mean * current.runs > max_time_ns
                or elapsed > 120.0e9
            ):
                break
    return _stats(durations)
