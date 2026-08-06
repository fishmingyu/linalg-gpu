"""Robust floor search below the promoted repeated512 seed width 40.

Widths 32/36 retain the promoted cross-eigenspace Sylvester correction and
final Newton step.  Width 24 is also screened, but cannot span a planted
32-dimensional eigenspace and is never repaired or credited through fallback.
Only the n512 repeated helper is patched during parent measurements.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import re
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "f180b4d9cded7ea2c27aaf21204d5f6c7936facf09ed08cc9d7a6562d03d20a6"
DECLARED_SEED = 770001
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub.mixed_repeated_krylov_eigh
METRICS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_orthogonality_residual",
)


def make_generalized_solver():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def mixed_repeated_krylov_eigh(",
        "def bw543_repeated_krylov_eigh(",
        1,
    )
    target = "if n == 512 and seed_width == 40:"
    if source.count(target) != 1:
        raise RuntimeError("repeated width40 correction template changed")
    source = source.replace(target, "if n == 512:", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["bw543_repeated_krylov_eigh"]


GENERALIZED = make_generalized_solver()


def source_hash():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def parse_metrics(message: str):
    result = {}
    for name in METRICS:
        match = re.search(rf"{name}=([0-9.eE+-]+)", message)
        result[name] = float(match.group(1)) if match else None
    return result


@contextmanager
def forced_width(width: int):
    previous = sub.mixed_repeated_krylov_eigh

    def replacement(data, *args, **kwargs):
        if data.shape[-1] == 512:
            return GENERALIZED(data, seed_width=width)
        return ORIGINAL(data, *args, **kwargs)

    sub.mixed_repeated_krylov_eigh = replacement
    try:
        yield
    finally:
        sub.mixed_repeated_krylov_eigh = previous


@torch.no_grad()
def parent(data: torch.Tensor, width: int | None):
    if width is None:
        return sub.custom_kernel(data)
    with forced_width(width):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def timed(function, repeats=12, warmups=3):
    for _ in range(warmups):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        value, output = elapsed(function)
        samples.append(value)
        del output
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


def paired_parent(data: torch.Tensor, width: int, pairs: int):
    for candidate in (False, True, True, False):
        output = parent(data, width if candidate else None)
        del output
    torch.cuda.synchronize()
    samples = {"production40": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production40", None), ("candidate", width))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, local_width in arms:
            value, output = elapsed(
                lambda local_width=local_width: parent(data, local_width)
            )
            del output
            samples[name].append(value)
            local[name] = value
        deltas.append(local["candidate"] - local["production40"])
        print("parent", pair_index, local, flush=True)
    production = statistics.median(samples["production40"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "width": width,
        "production40_median_ms": production,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "saving_ms": production - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "production40_samples_ms": samples["production40"],
        "candidate_samples_ms": samples["candidate"],
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def evaluate_width(width: int, seed_count: int = 24):
    rows = []
    for index in range(seed_count):
        seed = ACTUAL_SEED + 104729 * index
        data = generate_input(640, 512, 2, seed, "mixed")
        repeated = sub.mixed_profile_masks(data)["repeated"]
        local = data[repeated].contiguous()
        row = {
            "index": index,
            "seed": seed,
            "batch": local.shape[0],
            "checker": None,
            "metrics": None,
            "exception": None,
        }
        try:
            output = GENERALIZED(local, seed_width=width)
            checker = check_implementation(local, output)
            row["checker"] = checker
            row["metrics"] = parse_metrics(checker[1])
            del output
        except Exception as error:
            row["exception"] = repr(error)
        rows.append(row)
        del local, data
        if index % 4 == 0 or row["exception"] or not row["checker"][0]:
            print("subgroup", width, json.dumps(row), flush=True)

    successful = [row for row in rows if row["checker"] and row["checker"][0]]
    maxima = {
        name: max(
            row["metrics"][name]
            for row in successful
            if row["metrics"][name] is not None
        ) if successful else None
        for name in METRICS
    }
    all_pass = len(successful) == seed_count
    margin_pass = bool(
        all_pass
        and maxima["scaled_eigen_residual"] < 180.0
        and maxima["scaled_orthogonality_residual"] < 90.0
    )
    return {
        "width": width,
        "seeds": seed_count,
        "passed": len(successful),
        "all_pass": all_pass,
        "worst_metrics": maxima,
        "eigen_and_orth_below_90pct_gate": margin_pass,
        "eligible": all_pass and margin_pass,
        "rows": rows,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw543_mixed512_repeated_width_floor.json",
    )
    args = parser.parse_args()
    sha = source_hash()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"frozen submission changed: {sha}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")

    width32 = evaluate_width(32)
    # Width24 cannot supply the 32 independent vectors required for each
    # repeated eigenspace.  Execute one actual subgroup to record the raw
    # shape failure; do not repair or count fallback correctness.
    width24 = evaluate_width(24, seed_count=1)
    variants = {"32": width32, "24": width24}
    if not width32["eligible"]:
        variants["36"] = evaluate_width(36)

    eligible = [row for row in variants.values() if row["eligible"]]
    selected = min((row["width"] for row in eligible), default=None)
    actual = generate_input(640, 512, 2, ACTUAL_SEED, "mixed")
    subgroup_timing = {}
    actual_repeated = actual[
        sub.mixed_profile_masks(actual)["repeated"]
    ].contiguous()
    for width in (40,) + (() if selected is None else (selected,)):
        solver = ORIGINAL if width == 40 else GENERALIZED
        subgroup_timing[str(width)] = timed(
            lambda width=width, solver=solver: solver(
                actual_repeated, seed_width=width
            )
        )

    parent_checker = None
    parent_ab = None
    rotations = []
    if selected is not None:
        output = parent(actual, selected)
        parent_checker = check_implementation(actual, output)
        del output
        if parent_checker[0]:
            parent_ab = paired_parent(actual, selected, args.pairs)
    parent_gate = bool(
        parent_ab is not None
        and parent_ab["improvement_fraction"] >= 0.005
        and parent_ab["candidate_faster_pairs"] >= 0.75 * args.pairs
    )
    if parent_gate:
        for declared in ROTATIONS:
            data = generate_input(
                640, 512, 2, benchmark_input_seed(declared), "mixed"
            )
            output = parent(data, selected)
            rotations.append({
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                "checker": check_implementation(data, output),
            })
            del output, data
    rotations_ok = bool(
        parent_gate
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"][0] for row in rotations)
    )
    decision = (
        "promote_patch_only"
        if selected is not None and parent_gate and rotations_ok
        else "close: no width passes 24-seed raw margin gate"
        if selected is None
        else "close: actual parent correctness/performance"
        if not parent_gate
        else "close: rotation correctness"
    )
    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "variants": variants,
        "selected_width": selected,
        "subgroup_timing": subgroup_timing,
        "parent_checker": parent_checker,
        "parent_ab": parent_ab,
        "parent_gate_ge_0_5pct": parent_gate,
        "rotations": rotations,
        "rotations_ok": rotations_ok,
        "fallback_used_or_credited": False,
        "submission_modified": False,
        "decision": decision,
    }
    final_sha = source_hash()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during run: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "variants": {
            key: {
                name: row[name]
                for name in (
                    "width", "seeds", "passed", "worst_metrics",
                    "eigen_and_orth_below_90pct_gate", "eligible"
                )
            }
            for key, row in variants.items()
        },
        "selected_width": selected,
        "subgroup_timing": subgroup_timing,
        "parent_checker": parent_checker,
        "parent_ab": None if parent_ab is None else {
            key: value for key, value in parent_ab.items()
            if key not in (
                "production40_samples_ms", "candidate_samples_ms", "paired_deltas_ms"
            )
        },
        "rotations": rotations,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
