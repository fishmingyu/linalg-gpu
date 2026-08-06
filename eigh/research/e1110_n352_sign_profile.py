"""E1110: current-source phase profile for the shared n352 sign machinery."""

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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
OUTPUT = ROOT / "results/e1110_n352_sign_profile.json"
NAMES = (
    "_e133_n352_probe",
    "_e202_n352_symmetric_sign",
    "_e202_n352_symmetric_square",
    "_e202_n352_cqr176",
    "_e202_n352_low_only_split",
    "_e202_n352_child176_eigh",
    "_e202_small_n352_eigh",
    "_e209_geometric_magnitude_split_n352",
    "_lowrank_geometric352_eigh",
    "_certify_geometric_output",
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def record_calls(records):
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)


@torch.no_grad()
def elapsed(data):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = sub.custom_kernel(data)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def profile_case(data):
    warm = sub.custom_kernel(data)
    checker = list(check_implementation(data, warm))
    del warm
    torch.cuda.synchronize()
    samples = [elapsed(data) for _ in range(12)]
    records = []
    with record_calls(records):
        output = sub.custom_kernel(data)
    torch.cuda.synchronize()
    nested_checker = list(check_implementation(data, output))
    del output
    calls = [
        {
            "depth": depth,
            "name": name,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for depth, name, shape, begin, end in records
    ]
    return {
        "checker": checker,
        "nested_checker": nested_checker,
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "calls": calls,
    }


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = {
        "n352": generate_input(40, 352, 1, benchmark_input_seed(123456), "dense"),
        "geometric1024": generate_input(
            60,
            1024,
            0,
            benchmark_input_seed(780007),
            "lapack_dense_geometric_spectrum",
        ),
    }
    result = {
        "experiment": "E1110 shared n352 sign profile",
        "submission_sha256": EXPECTED,
        "cases": {name: profile_case(data) for name, data in cases.items()},
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    for name, row in result["cases"].items():
        print(name, row["median_ms"])
        for call in row["calls"]:
            print("  " * call["depth"], call["name"], call["shape"], call["milliseconds"])


if __name__ == "__main__":
    main()
