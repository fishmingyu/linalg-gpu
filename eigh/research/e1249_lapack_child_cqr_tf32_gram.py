"""E1249: route-local TF32 Gram screen for the two LAPACK child CQRs."""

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
OUTPUT = ROOT / "results/e1249_lapack_child_cqr_tf32_gram.json"
ORIGINAL = sub._lapack_child_cqr128
MODES = ("production", "first", "second", "both")
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@torch.no_grad()
def tf32_gram_cqr(matrix):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = matrix.mT @ matrix
        lower = torch.empty_like(gram)
        sub._e095_potrf128_kernel().launch(
            (matrix.shape[0], 1, 1),
            (128, 1, 1),
            (gram, lower, matrix.shape[0], 1.0e-6),
            shared_mem=(sub._E095_N128_TRI + 1) * 4,
        )
        inverse = sub._e959_lapack_inverse_lt128(lower)
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(mode):
    calls = {"value": 0}

    def wrapper(matrix):
        index = calls["value"]
        calls["value"] += 1
        enabled = mode == "both" or (mode == "first" and index == 0) or (
            mode == "second" and index == 1
        )
        return tf32_gram_cqr(matrix) if enabled else ORIGINAL(matrix)

    sub._lapack_child_cqr128 = ORIGINAL if mode == "production" else wrapper
    try:
        yield calls
    finally:
        sub._lapack_child_cqr128 = ORIGINAL


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data, mode):
    with patched(mode) as calls:
        output = sub.custom_kernel(data)
    return output, calls["value"]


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


def paired(data, pairs=24):
    for mode in MODES:
        parent(data, mode)
    torch.cuda.synchronize()
    samples = {mode: [] for mode in MODES}
    savings = {mode: [] for mode in MODES[1:]}
    for index in range(pairs):
        order = MODES if index & 1 == 0 else tuple(reversed(MODES))
        local = {}
        for mode in order:
            local[mode] = elapsed(lambda mode=mode: parent(data, mode)[0])
            samples[mode].append(local[mode])
        for mode in MODES[1:]:
            savings[mode].append(local["production"] - local[mode])
    return {
        "pairs": pairs,
        "median_ms": {
            mode: statistics.median(values) for mode, values in samples.items()
        },
        "median_paired_saving_ms": {
            mode: statistics.median(values) for mode, values in savings.items()
        },
        "wins": {
            mode: sum(value > 0 for value in values)
            for mode, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    outputs = {}
    checks = {}
    for mode in MODES:
        output, calls = parent(data, mode)
        outputs[mode] = output
        checks[mode] = {
            "calls": calls,
            "checker": list(check_implementation(data, output)),
            "q_max_abs_vs_production": None,
            "l_max_abs_vs_production": None,
        }
    for mode in MODES[1:]:
        checks[mode]["q_max_abs_vs_production"] = float(
            (outputs["production"][0] - outputs[mode][0]).abs().amax()
        )
        checks[mode]["l_max_abs_vs_production"] = float(
            (outputs["production"][1] - outputs[mode][1]).abs().amax()
        )
    timing = paired(data)
    viable = [mode for mode in MODES[1:] if checks[mode]["checker"][0]]
    best = max(
        viable,
        key=lambda mode: timing["median_paired_saving_ms"][mode],
        default=None,
    )
    rotations = []
    decision = "NO_GO"
    if best is not None and timing["median_paired_saving_ms"][best] >= 0.08:
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output, calls = parent(rotated, best)
            check = list(check_implementation(rotated, output))
            rotations.append(
                {"rotation": rotation, "checker": check, "calls": calls}
            )
            if not check[0] or calls != 2:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE_TO_WIDE_FUZZ"
    result = {
        "experiment": "E1249 LAPACK child CQR TF32 Gram screen",
        "submission_sha256": EXPECTED,
        "checks": checks,
        "timing": timing,
        "selected_mode": best,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
