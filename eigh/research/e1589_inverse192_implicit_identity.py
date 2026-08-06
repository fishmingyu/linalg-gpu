"""E1589: eliminate batched identity materialization in inverse-LT192.

The n192 CQR inverse paths clone a batched identity and feed it to the normal
right-TRSM kernel.  Initialize the exact same RHS directly in shared memory,
as the promoted n128 inverse kernel already does.  Panel arithmetic is
unchanged, so this candidate should be bitwise identical.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
import math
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
OUTPUT = ROOT / "results/e1589_inverse192_implicit_identity.json"
NAME = "e1589_inverse_lt192_implicit_identity"
ORIGINAL_NEAR = sub._nearrank_cqr192_inverse
ORIGINAL_RANK = sub._e1038_rankdef_root_cqr192_inverse
SHARED_BYTES = 192 * 33 * 4
CASES = {
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
}
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("right_trsm160_block16_rows32", NAME)
    )
    old = """        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows ? source[(long long)row * N + column] : 0.0f;"""
    new = """        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows && row == column ? 1.0f : 0.0f;"""
    if text.count(old) != 1:
        raise RuntimeError(f"identity anchor drift: {text.count(old)}")
    return text.replace(old, new, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def inverse_lt192(lower):
    output = torch.empty_like(lower)
    kernel().launch(
        (lower.shape[0], 6, 1),
        (256, 1, 1),
        (lower, lower, output, lower.shape[0], 192),
        shared_mem=SHARED_BYTES,
    )
    return output


@torch.no_grad()
def cqr_inverse(matrix, *, ridge, gram_precision, product_precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    inverse = inverse_lt192(lower)
    torch.set_float32_matmul_precision(product_precision)
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def near_candidate(matrix, *, ridge=1.0e-6, gram_precision="highest"):
    return cqr_inverse(
        matrix,
        ridge=ridge,
        gram_precision=gram_precision,
        product_precision="high",
    )


@torch.no_grad()
def rank_candidate(matrix, *, ridge=1.0e-6, gram_precision="highest"):
    return cqr_inverse(
        matrix,
        ridge=ridge,
        gram_precision=gram_precision,
        product_precision="highest",
    )


@contextmanager
def patched(enabled):
    sub._nearrank_cqr192_inverse = near_candidate if enabled else ORIGINAL_NEAR
    sub._e1038_rankdef_root_cqr192_inverse = rank_candidate if enabled else ORIGINAL_RANK
    try:
        yield
    finally:
        sub._nearrank_cqr192_inverse = ORIGINAL_NEAR
        sub._e1038_rankdef_root_cqr192_inverse = ORIGINAL_RANK


def make_data(spec, rotation=None):
    batch, n, cond, declared, case = spec
    if rotation is not None:
        declared = _combine(declared, rotation)
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def run(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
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


def paired(data, pairs=32):
    functions = {"production": lambda: run(data, False), "candidate": lambda: run(data, True)}
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def inverse_unit_test():
    data = make_data(CASES["rankdef512"])
    captured = []
    original = sub._e1038_rankdef_root_cqr192_inverse

    def wrapper(matrix, **kwargs):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(kwargs.get("gram_precision", "highest"))
        gram = matrix.mT @ matrix
        torch.set_float32_matmul_precision(previous)
        lower = torch.empty_like(gram)
        sub._rankdef_potrf192_kernel().launch(
            (matrix.shape[0], 1, 1), (256, 1, 1),
            (gram, lower, matrix.shape[0], float(kwargs.get("ridge", 1.0e-6))),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )
        captured.append(lower.detach())
        return original(matrix, **kwargs)

    sub._e1038_rankdef_root_cqr192_inverse = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
    finally:
        sub._e1038_rankdef_root_cqr192_inverse = original
    lower = captured[0]
    identity = torch.eye(192, device=lower.device).expand(lower.shape[0], -1, -1).clone()
    production = sub._rankdef_right_solve192(identity, lower)
    candidate = inverse_lt192(lower)
    torch.cuda.synchronize()
    return {
        "shape": list(lower.shape),
        "bitwise": bool(torch.equal(production, candidate)),
        "max_abs": float((production - candidate).abs().amax()),
    }


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    unit = inverse_unit_test()
    print("inverse", unit, flush=True)
    result = {
        "experiment": "E1589 implicit identity inverse-LT192",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "inverse_unit": unit,
        "cases": {},
    }
    log_speedup = 0.0
    for label, spec in CASES.items():
        data = make_data(spec)
        old = run(data, False)
        new = run(data, True)
        torch.cuda.synchronize()
        equality = {
            "vectors": bool(torch.equal(old[0], new[0])),
            "values": bool(torch.equal(old[1], new[1])),
            "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
            "values_max_abs": float((old[1] - new[1]).abs().amax()),
        }
        checker = list(check_implementation(data, new))
        timing = paired(data) if checker[0] and all((equality["vectors"], equality["values"])) else None
        if timing is not None:
            log_speedup += math.log(
                timing["medians_ms"]["production"] / timing["medians_ms"]["candidate"]
            )
        result["cases"][label] = {"equality": equality, "checker": checker, "timing": timing}
        print(label, equality, checker, timing, flush=True)
        del data, old, new
        torch.cuda.empty_cache()
    result["log_speedup_sum"] = log_speedup
    result["projected_full13_geomean_factor"] = math.exp(-log_speedup / 13.0)
    result["decision"] = (
        "CONTINUE_ROTATIONS"
        if unit["bitwise"]
        and all(row["timing"] is not None for row in result["cases"].values())
        and log_speedup >= 0.010
        else "NO_GO_PARENT_GATE"
    )
    result["rotations"] = []
    if result["decision"] == "CONTINUE_ROTATIONS":
        for label, spec in CASES.items():
            for rotation in ROTATIONS:
                data = make_data(spec, rotation)
                old = run(data, False)
                new = run(data, True)
                checker = list(check_implementation(data, new))
                row = {
                    "case": label,
                    "rotation": rotation,
                    "checker": checker,
                    "vectors_bitwise": bool(torch.equal(old[0], new[0])),
                    "values_bitwise": bool(torch.equal(old[1], new[1])),
                }
                result["rotations"].append(row)
                print("rotation", row, flush=True)
                del data, old, new
                if not checker[0] or not row["vectors_bitwise"] or not row["values_bitwise"]:
                    break
    result["promote"] = bool(
        result["decision"] == "CONTINUE_ROTATIONS"
        and len(result["rotations"]) == len(CASES) * len(ROTATIONS)
        and all(row["checker"][0] and row["vectors_bitwise"] and row["values_bitwise"] for row in result["rotations"])
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "log_speedup_sum": log_speedup,
        "projected_full13_geomean_factor": result["projected_full13_geomean_factor"],
        "decision": result["decision"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
