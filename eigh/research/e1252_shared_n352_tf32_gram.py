"""E1252: TF32 Gram screen for shared n352 CQR176 checkpoints."""

from contextlib import contextmanager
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
EXPECTED = "acb1462a9014b37ac390e3886d49d143b80cc532c1e8a372319540e338b28b1d"
OUTPUT = ROOT / "results/e1252_shared_n352_tf32_gram.json"
ORIGINAL = sub._e202_n352_cqr176
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@torch.no_grad()
def candidate_cqr(matrix):
    batch, rows, _ = matrix.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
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
    sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
        (batch, (rows + 15) // 16, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows),
        shared_mem=176 * 16 * 4,
    )
    return output


@contextmanager
def patched(enabled):
    sub._e202_n352_cqr176 = candidate_cqr if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_cqr176 = ORIGINAL


CASES = {
    "n352": (40, 352, 1, 123456, "dense"),
    "geometric1024": (
        60,
        1024,
        0,
        780007,
        "lapack_dense_geometric_spectrum",
    ),
}


def matrix(label, rotation=None):
    batch, n, cond, declared, case = CASES[label]
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared), case
    )


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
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


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, name in order:
            local[name] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    results = {}
    safe = True
    for label in CASES:
        data = matrix(label)
        production = parent(data, False)
        candidate = parent(data, True)
        check = list(check_implementation(data, candidate))
        timing = paired(data)
        results[label] = {
            "checker": check,
            "q_max_abs_vs_production": float(
                (production[0] - candidate[0]).abs().amax()
            ),
            "l_max_abs_vs_production": float(
                (production[1] - candidate[1]).abs().amax()
            ),
            "timing": timing,
        }
        safe &= check[0]
    aggregate_log = sum(
        __import__("math").log(
            row["timing"]["production_median_ms"]
            / row["timing"]["candidate_median_ms"]
        )
        for row in results.values()
    )
    rotations = []
    decision = "NO_GO"
    if safe and aggregate_log >= 0.02:
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            local = {"rotation": rotation, "cases": {}}
            for label in CASES:
                data = matrix(label, rotation)
                output = parent(data, True)
                check = list(check_implementation(data, output))
                local["cases"][label] = check
                if not check[0]:
                    decision = "NO_GO_ROTATION"
            rotations.append(local)
            if decision == "NO_GO_ROTATION":
                break
        else:
            decision = "PROMOTE_TO_WIDE_FUZZ"
    result = {
        "experiment": "E1252 shared n352 TF32 Gram",
        "submission_sha256": EXPECTED,
        "cases": results,
        "aggregate_log_speedup": aggregate_log,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
