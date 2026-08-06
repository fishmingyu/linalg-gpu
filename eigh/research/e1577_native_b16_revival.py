"""E1577: re-evaluate the exact B16 algorithm on the current mixed512 DAG."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
ARCHIVE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
OUTPUT = ROOT / "results/e1577_native_b16_revival.json"
ORIGINAL = sub._mixed512_owned_exact_packed


def load_archive():
    spec = importlib.util.spec_from_file_location("e1577_archive", ARCHIVE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {ARCHIVE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = load_archive()


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def b16_leaf(data: torch.Tensor):
    batch = data.shape[0]
    reduced = data.clone()
    reflectors = torch.zeros(
        (batch, 512, 32, 16), device=data.device, dtype=torch.float32
    )
    old._band16_reduction_kernel().launch(
        (batch * 8, 1, 1), (256, 1, 1), (reduced, reflectors)
    )
    vectors = torch.empty_like(data)
    values = torch.empty((batch, 512), device=data.device, dtype=torch.float32)
    workspace = torch.empty_like(data)
    sub._e187_mixed_tridiag24_kernel().launch(
        (batch * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
        (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (reduced, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(vectors, values, gap=1.0e-4)
    output = torch.empty_like(data)
    old._band16_backtransform_kernel(True).launch(
        (batch * 32, 1, 1),
        (256, 1, 1),
        (vectors, output, reflectors),
        shared_mem=old._BAND16_BACKTRANSFORM_SHARED_BYTES,
    )
    return output, values


@torch.no_grad()
def candidate_owned(dense_exact, band_input, repair_prefix_count):
    if dense_exact.shape[0]:
        return ORIGINAL(dense_exact, band_input, repair_prefix_count)
    empty_values = band_input.new_empty((0, 512))
    return (dense_exact, empty_values), b16_leaf(band_input)


@contextmanager
def patched(enabled: bool):
    sub._mixed512_owned_exact_packed = candidate_owned if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._mixed512_owned_exact_packed = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data):
    captured = []

    def capture(dense_exact, band_input, repair_prefix_count):
        captured.append(band_input.detach().clone())
        return ORIGINAL(dense_exact, band_input, repair_prefix_count)

    sub._mixed512_owned_exact_packed = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._mixed512_owned_exact_packed = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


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


def paired(functions, pairs):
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
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": medians,
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = capture_band(data)
    production = ORIGINAL(band[:0], band, 0)[1]
    candidate = b16_leaf(band)
    checks = {
        "production": list(check_implementation(band, production)),
        "candidate": list(check_implementation(band, candidate)),
        "parent": list(check_implementation(data, parent(data, True))),
    }
    stage = paired(
        {
            "production": lambda: ORIGINAL(band[:0], band, 0)[1],
            "candidate": lambda: b16_leaf(band),
        },
        20,
    )
    parent_timing = None
    if all(row[0] for row in checks.values()) and stage["paired_saving_median_ms"] >= 0.15:
        parent_timing = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            24,
        )
    decision = "NO_GO_STAGE"
    if not all(row[0] for row in checks.values()):
        decision = "NO_GO_CORRECTNESS"
    elif parent_timing is not None:
        decision = (
            "CONTINUE_ROBUSTNESS"
            if parent_timing["paired_saving_median_ms"] >= 0.10
            and parent_timing["wins"] >= 15
            else "NO_GO_PARENT"
        )
    result = {
        "experiment": "E1577 native B16 revival",
        "submission_sha256": digest(),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "checks": checks,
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
