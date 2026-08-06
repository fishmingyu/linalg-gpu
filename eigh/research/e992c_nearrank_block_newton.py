"""E992c: push nearrank's final full-rank Newton into orthogonal blocks.

The complete QR already makes null and positive mutually orthogonal.  Screen
whether the final 1024-column polar correction can be owned by the 768-column
positive eigenspace (and optionally the 256-column null block) instead.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
EXPECTED = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992c_nearrank_block_newton_74d6b9f3.json"
ORIGINAL = sub.nearrank1024_qr_candidate
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703)


OLD = '''    vectors = torch.cat((null, positive @ rotation), dim=-1)
    # One TF32 Newton step is sufficient (orthogonality scaled residual < 9)
    # and is substantially cheaper than Newton inside the complete QR helper.
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
'''


def polar(matrix: torch.Tensor) -> torch.Tensor:
    gram = matrix.mT @ matrix
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    return matrix @ gram


REPLACEMENTS = {
    "rotation": '''    rotation = _e992c_polar(rotation)
    vectors = torch.cat((null, positive @ rotation), dim=-1)
''',
    "positive": '''    positive_vectors = positive @ rotation
    positive_vectors = _e992c_polar(positive_vectors)
    vectors = torch.cat((null, positive_vectors), dim=-1)
''',
    "blocks": '''    positive_vectors = positive @ rotation
    positive_vectors = _e992c_polar(positive_vectors)
    null = _e992c_polar(null)
    vectors = torch.cat((null, positive_vectors), dim=-1)
''',
}


sub._e992c_polar = polar


def build_variant(label: str):
    source = inspect.getsource(ORIGINAL)
    if source.count(OLD) != 1:
        raise RuntimeError("outer Newton anchor changed")
    name = f"_e992c_nearrank_{label}_newton"
    source = source.replace(
        "def nearrank1024_qr_candidate(", f"def {name}(", 1
    ).replace(OLD, REPLACEMENTS[label], 1)
    exec(source, sub.__dict__)
    return sub.__dict__[name]


VARIANTS = {label: build_variant(label) for label in REPLACEMENTS}


@contextmanager
def patched(label: str):
    sub.nearrank1024_qr_candidate = (
        ORIGINAL if label == "production" else VARIANTS[label]
    )
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL


def matrix(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def call(data, label: str, raw: bool = False):
    with patched(label):
        if raw:
            return sub._nearrank1024_eigh(
                data,
                low_precision_projector=True,
                low_precision_sign=True,
            )
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, label: str) -> dict:
    fallback = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (1024, 1024):
            fallback["calls"] += 1
            fallback["rows"] += value.shape[0]
        return ORIGINAL_EIGH(value, *args, **kwargs)

    torch.linalg.eigh = eigh
    try:
        output = call(data, label, raw=False)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    result = {
        "checker": list(check_implementation(data, output)),
        "fallback": fallback,
    }
    del output
    return result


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


def paired(data, label, pairs=24):
    functions = {
        "production": lambda: call(data, "production"),
        "candidate": lambda: call(data, label),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix()
    production_audit = audited(data, "production")
    variants = {}
    survivors = []
    for label in VARIANTS:
        raw_output = call(data, label, raw=True)
        raw_checker = list(check_implementation(data, raw_output))
        del raw_output
        audit = audited(data, label)
        row = {
            "raw_checker": raw_checker,
            "guarded": audit,
            "timing": None,
            "rotations": [],
        }
        if (
            raw_checker[0]
            and audit["checker"][0]
            and audit["fallback"] == production_audit["fallback"]
        ):
            row["timing"] = paired(data, label)
            if row["timing"]["median_paired_saving_ms"] >= 0.30:
                survivors.append(label)
        variants[label] = row
        print(label, raw_checker[0], audit, row["timing"], flush=True)

    for rotation in ROTATIONS:
        rotated = matrix(rotation)
        production = audited(rotated, "production")
        for label in survivors:
            raw_output = call(rotated, label, raw=True)
            raw_checker = list(check_implementation(rotated, raw_output))
            del raw_output
            guard = audited(rotated, label)
            variants[label]["rotations"].append(
                {
                    "global_seed": rotation,
                    "raw_checker": raw_checker,
                    "guarded": guard,
                    "production_fallback": production["fallback"],
                }
            )
            print(rotation, label, raw_checker[0], guard, flush=True)
        del rotated

    for label, row in variants.items():
        timing = row["timing"]
        row["decision"] = bool(
            timing is not None
            and timing["median_paired_saving_ms"] >= 0.30
            and timing["wins"] >= 18
            and len(row["rotations"]) == len(ROTATIONS)
            and all(item["raw_checker"][0] for item in row["rotations"])
            and all(item["guarded"]["checker"][0] for item in row["rotations"])
            and all(
                item["guarded"]["fallback"] == item["production_fallback"]
                for item in row["rotations"]
            )
        )
    result = {
        "experiment": "E992c nearrank block-owned final Newton",
        "submission_sha256": digest,
        "production_audit": production_audit,
        "variants": variants,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
