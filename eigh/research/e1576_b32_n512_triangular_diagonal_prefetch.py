"""E1576: avoid staging the unused upper half of each native-band diagonal tile."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1576_b32_n512_triangular_diagonal_prefetch.json"
NAME = "e1576_n512_lower_triangular_diagonal_prefetch"
ORIGINAL = sub._e1214_band32_to_tridiagonal_n512


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = sub._e1214_n512_lower_source().replace(
        sub._E1214_N512_LOWER_NAME, NAME, 1
    )
    old = "if (row < length && lane < length) {"
    new = "if (row < length && lane <= row) {"
    if source.count(old) != 1:
        raise RuntimeError(f"diagonal staging anchor count {source.count(old)}")
    return source.replace(old, new, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(enabled: bool):
    sub._e1214_band32_to_tridiagonal_n512 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e1214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e1214_band32_to_tridiagonal_n512 = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e1214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one native-band call, got {len(captured)}")
    return captured[0]


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions: dict[str, object], pairs: int) -> dict:
    names = tuple(functions)
    for name in names:
        functions[name]()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    savings = [
        base - trial
        for base, trial in zip(samples["production"], samples["candidate"])
    ]
    return {
        "medians_ms": medians,
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA queue required")
    data = matrix()
    band = capture_band(data)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "shape": list(band.shape),
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
    }
    stage = paired(
        {"production": lambda: ORIGINAL(band), "candidate": lambda: chase(band)},
        32,
    )
    checked = list(check_implementation(data, parent(data, True)))
    parent_timing = None
    if (
        equality["matrix"]
        and equality["reflectors"]
        and checked[0]
        and stage["paired_saving_median_ms"] >= 0.15
    ):
        parent_timing = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            32,
        )
    decision = "NO_GO_STAGE"
    if not equality["matrix"] or not equality["reflectors"] or not checked[0]:
        decision = "NO_GO_CORRECTNESS"
    elif parent_timing is not None:
        decision = (
            "CONTINUE_ROBUSTNESS"
            if parent_timing["paired_saving_median_ms"] >= 0.10
            and parent_timing["wins"] >= 20
            else "NO_GO_PARENT"
        )
    result = {
        "experiment": "E1576 n512 lower triangular diagonal prefetch",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "checker": checked,
        "stage": stage,
        "parent": parent_timing,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
