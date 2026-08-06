"""E1701: retune the n352 child176 reducer/solve for its batch-80 workload."""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1701_n352_child176_stride_steps.json"
STRIDES = (176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 188, 192)
STEPS = (18, 19, 20)
ORIGINAL = sub._e202_n352_child176_eigh
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 1234, 31337)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def reducer(stride: int):
    name = f"e1701_reduce176_s{stride}"
    source = sub._e185_reduce176_block4_source()
    source = source.replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name, 1)
    anchor = "constexpr int N=176,STRIDE=180,TRI=N*STRIDE,B=4;"
    replacement = f"constexpr int N=176,STRIDE={stride},TRI=N*STRIDE,B=4;"
    if source.count(anchor) != 1:
        raise RuntimeError("E1701 stride anchor changed")
    source = source.replace(anchor, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def shared_bytes(stride):
    return (176 * stride + 2 * 4 * 176 + 176 + 32 + 2 * 4) * 4


def allocate(data):
    values = torch.empty(data.shape[:-1], device=data.device)
    return (
        torch.empty_like(data), values, torch.empty_like(values),
        torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64),
    )


def launch_reduce(data, stride, work):
    saved, diagonal, off, timers = work
    reducer(stride).launch(
        (data.shape[0], 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=shared_bytes(stride),
    )
    return saved


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(a, b, pairs=32):
    a(); b(); b(); a(); torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = ((a, aa, "a"), (b, bb, "b")) if index % 2 == 0 else (
            (b, bb, "b"), (a, aa, "a")
        )
        local = {}
        for function, values, label in order:
            local[label] = elapsed(function)
            values.append(local[label])
        savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa),
        "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def child_candidate(data, stride=180, steps=20):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reducer(stride).launch(
        (batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=shared_bytes(stride),
    )
    sub._e148_solve176_kernel(steps, parallel_mgs=True).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(stride, steps):
    sub._e202_n352_child176_eigh = (
        ORIGINAL if stride == 180 and steps == 20
        else lambda data: child_candidate(data, stride, steps)
    )
    try:
        yield
    finally:
        sub._e202_n352_child176_eigh = ORIGINAL


def parent(data, stride, steps):
    with patched(stride, steps):
        return sub.custom_kernel(data)


def matrix_for(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(
        40, 352, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    stats = sub._e096_fused_lanczos3(data, steps=3, probes=1)
    _, children = sub._e202_n352_low_only_split(data, stats)
    works = {stride: allocate(children) for stride in STRIDES}
    for stride in STRIDES:
        launch_reduce(children, stride, works[stride])
    torch.cuda.synchronize()
    samples = {stride: [] for stride in STRIDES}
    for repeat in range(24):
        order = STRIDES if repeat % 2 == 0 else tuple(reversed(STRIDES))
        for stride in order:
            samples[stride].append(elapsed(
                lambda stride=stride: launch_reduce(children, stride, works[stride])
            ))
    medians = {
        stride: statistics.median(values) for stride, values in samples.items()
    }
    selected_stride = min(medians, key=medians.get)

    screens = []
    candidates = [(selected_stride, step) for step in STEPS]
    if selected_stride != 180:
        candidates.append((180, 19))
    for stride, steps in candidates:
        output = parent(data, stride, steps)
        checked = list(check_implementation(data, output))
        timing = paired(
            lambda: parent(data, 180, 20),
            lambda stride=stride, steps=steps: parent(data, stride, steps),
        ) if checked[0] else None
        row = {
            "stride": stride, "steps": steps,
            "checker": checked, "parent_ab": timing,
        }
        screens.append(row)
        print(json.dumps(row), flush=True)

    passing = [
        row for row in screens if row["parent_ab"] is not None
        and row["parent_ab"]["paired_saving_median_ms"] >= 0.02
    ]
    selected = max(
        passing,
        key=lambda row: row["parent_ab"]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if selected is not None:
        for rotation in ROTATIONS:
            rotated = matrix_for(rotation)
            rotations.append({
                "rotation": rotation,
                "checker": list(check_implementation(
                    rotated,
                    parent(rotated, selected["stride"], selected["steps"]),
                )),
            })
            print(json.dumps(rotations[-1]), flush=True)
    result = {
        "experiment": "E1701 n352 child176 stride/steps",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "reducer_medians_ms": {str(k): v for k, v in medians.items()},
        "selected_stride": selected_stride,
        "screens": screens,
        "selected": selected,
        "rotations": rotations,
        "decision": (
            "CONTINUE" if selected is not None
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
