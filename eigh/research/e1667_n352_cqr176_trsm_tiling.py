"""E1667: current-source CQR176 right-TRSM tiling sweep.

The n352 split executes three identical CQR176 boundaries.  Gram and POTRF
remain unchanged; only the row tile and CTA size of the order-preserving right
TRSM are swept.  Every candidate must be bitwise equal on all three captured
call-site inputs before timing.  The best bundle is then checked at the parent.
"""

from __future__ import annotations

from contextlib import contextmanager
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
EXPECTED = "1bb186971f687985f545e0078694831070be9fbb4cd6937d7cbcf45d0d2c23e0"
OUTPUT = ROOT / "results/e1667_n352_cqr176_trsm_tiling.json"
ORIGINAL = sub._e202_n352_cqr176
CONFIGS = tuple(
    (rows, threads)
    for rows in (8, 16, 32, 44, 64, 88)
    for threads in (128, 256, 512)
    if threads >= rows
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def trsm_kernel(rows, threads):
    name = f"e1667_right_trsm176_r{rows}_t{threads}"
    source = sub._N176_CHOLESKYQR_SOURCE
    old = "void right_trsm176_block16_rows32("
    if source.count(old) != 1 or source.count("constexpr int ROWS = 32;") != 1:
        raise RuntimeError("E1667 TRSM source anchor changed")
    source = source.replace(old, f"void {name}(", 1).replace(
        "constexpr int ROWS = 32;", f"constexpr int ROWS = {rows};", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def candidate_cqr(matrix, precision="highest", *, rows, threads):
    batch, matrix_rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (gram, lower, batch, 1.0e-6),
        shared_mem=(176 * 176 + 1) * 4,
    )
    output = torch.empty_like(matrix)
    trsm_kernel(rows, threads).launch(
        (batch, (matrix_rows + rows - 1) // rows, 1),
        (threads, 1, 1),
        (matrix, lower, output, batch, matrix_rows),
        shared_mem=176 * rows * 4,
    )
    return output


@contextmanager
def patched(config):
    if config is None:
        sub._e202_n352_cqr176 = ORIGINAL
    else:
        rows, threads = config

        def replacement(matrix, precision="highest"):
            return candidate_cqr(
                matrix, precision, rows=rows, threads=threads
            )

        sub._e202_n352_cqr176 = replacement
    try:
        yield
    finally:
        sub._e202_n352_cqr176 = ORIGINAL


def parent(data, config):
    with patched(config):
        return sub.custom_kernel(data)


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


def paired(functions, pairs=20):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    names = tuple(functions)
    samples = {name: [] for name in names}
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    return {
        "pairs": pairs,
        "medians_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
    }


@torch.no_grad()
def capture_inputs(data):
    captured = []

    def wrapper(matrix, precision="highest"):
        captured.append((matrix.clone(), precision))
        return ORIGINAL(matrix, precision)

    sub._e202_n352_cqr176 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e202_n352_cqr176 = ORIGINAL
    if len(captured) != 3:
        raise RuntimeError(f"expected three CQR calls, got {len(captured)}")
    return output, captured


@torch.no_grad()
def bundle(captured, config):
    outputs = []
    if config is None:
        for matrix, precision in captured:
            outputs.append(ORIGINAL(matrix, precision))
    else:
        rows, threads = config
        for matrix, precision in captured:
            outputs.append(
                candidate_cqr(
                    matrix, precision, rows=rows, threads=threads
                )
            )
    return outputs


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(
        40, 352, 1, benchmark_input_seed(123456), "dense"
    )
    production_parent, captured = capture_inputs(data)
    reference = bundle(captured, None)
    rows = []
    passing = []
    for config in CONFIGS:
        trial = bundle(captured, config)
        torch.cuda.synchronize()
        bitwise = [
            bool(torch.equal(expected, actual))
            for expected, actual in zip(reference, trial)
        ]
        row = {
            "rows": config[0],
            "threads": config[1],
            "bitwise_calls": bitwise,
        }
        rows.append(row)
        print(row, flush=True)
        if all(bitwise):
            passing.append(config)
        del trial

    functions = {"production": lambda: bundle(captured, None)}
    for config in passing:
        functions[f"r{config[0]}_t{config[1]}"] = (
            lambda config=config: bundle(captured, config)
        )
    bundle_timing = paired(functions, pairs=20)
    production_ms = bundle_timing["medians_ms"]["production"]
    ranked = sorted(
        passing,
        key=lambda config: bundle_timing["medians_ms"]
        [f"r{config[0]}_t{config[1]}"],
    )
    best = ranked[0] if ranked else None

    parent_checker = parent_timing = None
    if best is not None:
        candidate_parent = parent(data, best)
        parent_checker = list(check_implementation(data, candidate_parent))
        if parent_checker[0]:
            parent_timing = paired(
                {
                    "production": lambda: parent(data, None),
                    "candidate": lambda: parent(data, best),
                },
                pairs=32,
            )
    result = {
        "experiment": "E1667 n352 CQR176 TRSM tiling sweep",
        "submission_sha256": digest(),
        "production_parent_checker": list(
            check_implementation(data, production_parent)
        ),
        "configs": rows,
        "bundle_timing": bundle_timing,
        "bundle_production_ms": production_ms,
        "best": list(best) if best else None,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": (
            "CONTINUE"
            if best is not None
            and parent_checker is not None
            and parent_checker[0]
            and parent_timing["medians_ms"]["candidate"]
            <= 0.98 * parent_timing["medians_ms"]["production"]
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
