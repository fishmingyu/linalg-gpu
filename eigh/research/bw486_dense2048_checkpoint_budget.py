"""Current-leaf dense2048 root/child range checkpoint audit.

All variants retain ``_e503_large_dense_recursive512_leaf``.  Research-only
monkey patches preserve the production output guard and never edit
``submission.py``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, asdict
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
FROZEN_HASH = "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
DECLARED_SEED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_DECLARED = tuple(224466 + 7919 * (index + 1) for index in range(8))
ORIGINAL_SPECTRAL = sub.spectral_split_eigh_2048
ORIGINAL_FINISH = sub._asymmetric_split_finish


@dataclass(frozen=True)
class Config:
    name: str
    root_range: int = 8
    child_range: int = 8
    skip_root_first: bool = False
    skip_child_first: bool = False
    strong_root_p8: bool = False
    strong_child_p8: bool = False


CONFIGS = (
    Config("root4", root_range=4),
    Config("child4", child_range=4),
    Config("both4", root_range=4, child_range=4),
    Config("skip_root0", skip_root_first=True),
    Config("skip_child0", skip_child_first=True),
    Config("skip_both0", skip_root_first=True, skip_child_first=True),
    Config("strong_root_p8", strong_root_p8=True),
    Config("strong_child_p8", strong_child_p8=True),
    Config("strong_both_p8", strong_root_p8=True, strong_child_p8=True),
)
BASELINE = Config("production")


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for_seed(seed: int) -> torch.Tensor:
    return generate_input(8, 2048, 1, seed, "dense")


def actual_matrix() -> torch.Tensor:
    return matrix_for_seed(benchmark_input_seed(DECLARED_SEED))


def orthogonalizer(config: Config):
    root_calls = 0
    child_calls = 0

    def apply(matrix: torch.Tensor, **kwargs):
        nonlocal root_calls, child_calls
        rank = matrix.shape[-1]
        if rank == 1024:
            index = root_calls
            root_calls += 1
            if config.skip_root_first and index == 0:
                # Production's owned in-place normalizer is capped at 1024
                # rows.  The root basis is 2048x1024, so use the exact same
                # column-scaling operation through PyTorch for this research
                # checkpoint ablation.
                inverse = torch.rsqrt(
                    matrix.square().sum(dim=1, keepdim=True).clamp_min_(1.0e-40)
                )
                return matrix * inverse
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            index = child_calls
            child_calls += 1
            if config.skip_child_first and index == 0:
                return sub.normalize_columns_(matrix)
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return apply


@contextmanager
def strong_power(config: Config):
    def wrapper(matrix, eye, low_projector, low, **kwargs):
        n = matrix.shape[-1]
        strong = (
            (n == 2048 and config.strong_root_p8)
            or (n == 1024 and config.strong_child_p8)
        )
        if strong and kwargs.get("range_iterations") == 8:
            # The production finish builds P^4 and applies/CQRs it twice.
            # reorth=8 builds P^8 and applies/CQRs once: identical final
            # projector exponent, stronger pre-checkpoint filtering.
            kwargs["reorthogonalize_every"] = 8
        return ORIGINAL_FINISH(matrix, eye, low_projector, low, **kwargs)

    sub._asymmetric_split_finish = wrapper
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


@torch.no_grad()
def raw_solve(data: torch.Tensor, config: Config):
    with strong_power(config):
        return ORIGINAL_SPECTRAL(
            data,
            sign_iterations=3,
            range_iterations=config.root_range,
            reorthogonalize_every=4,
            lanczos_steps=3,
            split_levels=2,
            child_sign_iterations=5,
            child_range_iterations=config.child_range,
            child_lanczos_steps=3,
            child_boundary_width=0,
            boundary_width=0,
            newton_steps=1,
            rayleigh_values=True,
            low_precision_sign=True,
            asymmetric_high_iterations=1,
            asymmetric_direct_complement=False,
            asymmetric_normalize_high=False,
            orthogonalize_fn=orthogonalizer(config),
            leaf_solver=sub._e503_large_dense_recursive512_leaf,
        )


@contextmanager
def patched_parent(config: Config | None):
    if config is None:
        yield
        return

    def spectral_wrapper(data, **kwargs):
        kwargs["range_iterations"] = config.root_range
        kwargs["child_range_iterations"] = config.child_range
        kwargs["orthogonalize_fn"] = orthogonalizer(config)
        # Explicitly retain the new production recursive leaf.
        kwargs["leaf_solver"] = sub._e503_large_dense_recursive512_leaf
        return ORIGINAL_SPECTRAL(data, **kwargs)

    sub.spectral_split_eigh_2048 = spectral_wrapper
    sub._asymmetric_split_finish = (
        lambda matrix, eye, low_projector, low, **kwargs:
        _finish_dispatch(config, matrix, eye, low_projector, low, kwargs)
    )
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPECTRAL
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def _finish_dispatch(config, matrix, eye, low_projector, low, kwargs):
    n = matrix.shape[-1]
    strong = (
        (n == 2048 and config.strong_root_p8)
        or (n == 1024 and config.strong_child_p8)
    )
    if strong and kwargs.get("range_iterations") == 8:
        kwargs["reorthogonalize_every"] = 8
    return ORIGINAL_FINISH(matrix, eye, low_projector, low, **kwargs)


@torch.no_grad()
def parent(data: torch.Tensor, config: Config | None):
    with patched_parent(config):
        return sub.custom_kernel(data)


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired(production, candidate, pairs: int) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            clear_l2_cache()
            value, output = elapsed(function)
            samples[name].append(value)
            local[name] = value
            del output
        savings.append(local["production"] - local["candidate"])
    production_ms = statistics.median(samples["production"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_ms,
        "candidate_median_ms": candidate_ms,
        "independent_saving_ms": production_ms - candidate_ms,
        "paired_saving_median_ms": statistics.median(savings),
        "paired_reduction_fraction": statistics.median(savings) / production_ms,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def check(data, output):
    good, message = check_implementation(data, output)
    return [bool(good), message]


@torch.no_grad()
def robust_audit(config: Config) -> list[dict]:
    cases = [("actual", benchmark_input_seed(DECLARED_SEED))]
    cases.extend(
        (f"rotation_{seed}", _combine(DECLARED_SEED, seed))
        for seed in ROTATIONS
    )
    cases.extend(
        (f"extra_declared_{declared}", benchmark_input_seed(declared))
        for declared in EXTRA_DECLARED
    )
    rows = []
    for label, seed in cases:
        print("audit", config.name, label, flush=True)
        data = matrix_for_seed(seed)
        raw_output = raw_solve(data, config)
        parent_output = parent(data, config)
        rows.append({
            "label": label,
            "seed": seed,
            "raw_checker": check(data, raw_output),
            "parent_checker": check(data, parent_output),
        })
    return rows


@torch.no_grad()
def checkpoint_profile(data: torch.Tensor) -> dict:
    calls = []
    original_root = sub.cholesky_orthonormalize
    original_child = sub._e084_cholesky_orthonormalize512

    def root(matrix, **kwargs):
        if matrix.shape[-1] == 1024:
            calls.append(["root_rank1024", list(matrix.shape)])
        return original_root(matrix, **kwargs)

    def child(matrix, **kwargs):
        calls.append(["child_rank512", list(matrix.shape)])
        return original_child(matrix, **kwargs)

    sub.cholesky_orthonormalize = root
    sub._e084_cholesky_orthonormalize512 = child
    try:
        output = raw_solve(data, BASELINE)
        del output
        torch.cuda.synchronize()
    finally:
        sub.cholesky_orthonormalize = original_root
        sub._e084_cholesky_orthonormalize512 = original_child
    return {
        "calls": calls,
        "root_rank1024_count": sum(row[0] == "root_rank1024" for row in calls),
        "child_rank512_count": sum(row[0] == "child_rank512" for row in calls),
        "expected_per_level": "two low CQR plus one high CQR",
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "bw486_dense2048_checkpoint_budget.json",
    )
    args = parser.parse_args()
    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: expected {FROZEN_HASH}, got {before}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW486 requires default CUDA stream")
    actual = actual_matrix()
    profile = checkpoint_profile(actual)
    baseline_output = raw_solve(actual, BASELINE)
    baseline_check = check(actual, baseline_output)
    result = {
        "experiment": "BW486 current-leaf dense2048 checkpoint budget",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current,
            "default_stream": default,
        },
        "seed_semantics": {
            "declared": DECLARED_SEED,
            "actual": benchmark_input_seed(DECLARED_SEED),
            "rotations": list(ROTATIONS),
            "extra_declared": list(EXTRA_DECLARED),
        },
        "production_leaf": "_e503_large_dense_recursive512_leaf",
        "checkpoint_profile": profile,
        "baseline_raw_checker": baseline_check,
        "configs": {},
        "robust_candidates": [],
    }
    for config in CONFIGS:
        print("actual", config.name, flush=True)
        output = None
        raw_error = None
        try:
            output = raw_solve(actual, config)
            actual_check = check(actual, output)
        except Exception as error:
            raw_error = f"{type(error).__name__}: {error}"
            actual_check = [False, raw_error]
        row = {
            "config": asdict(config),
            "raw_error": raw_error,
            "actual_raw_checker": actual_check,
            "stage_24_pair": None,
            "actual_parent_checker": None,
            "parent_24_pair": None,
            "robust_audit": [],
        }
        try:
            parent_output = parent(actual, config)
            row["actual_parent_checker"] = check(actual, parent_output)
        except Exception as error:
            row["actual_parent_checker"] = [
                False, f"{type(error).__name__}: {error}"
            ]

        # A finite but checker-failing raw stage can still be repaired by the
        # unchanged production guard.  Measure its raw economics, then admit
        # it to parent A/B only when the stage has at least 0.5 ms budget and
        # the guarded actual output passes.
        if raw_error is None:
            print("stage24", config.name, flush=True)
            row["stage_24_pair"] = paired(
                lambda: raw_solve(actual, BASELINE),
                lambda config=config: raw_solve(actual, config),
                args.pairs,
            )
            if (
                row["stage_24_pair"]["paired_saving_median_ms"] >= 0.5
                and row["actual_parent_checker"][0]
            ):
                print("parent24", config.name, flush=True)
                row["parent_24_pair"] = paired(
                    lambda: parent(actual, None),
                    lambda config=config: parent(actual, config),
                    args.pairs,
                )
                if row["parent_24_pair"]["paired_saving_median_ms"] >= 0.5:
                    row["robust_audit"] = robust_audit(config)
                    all_pass = all(
                        audit["raw_checker"][0]
                        and audit["parent_checker"][0]
                        for audit in row["robust_audit"]
                    )
                    if all_pass:
                        result["robust_candidates"].append(config.name)
        result["configs"][config.name] = row

    result["decision"] = (
        "CANDIDATES_FOUND" if result["robust_candidates"] else "NO_CANDIDATE"
    )
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = before != after
    if after != before:
        raise RuntimeError(f"submission changed: {before} -> {after}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    compact = {}
    for name, row in result["configs"].items():
        compact[name] = {
            "actual_raw_pass": row["actual_raw_checker"][0],
            "raw_error": row["raw_error"],
            "actual_parent_pass": row["actual_parent_checker"][0],
            "stage_saving_ms": None if row["stage_24_pair"] is None else
                row["stage_24_pair"]["paired_saving_median_ms"],
            "parent_saving_ms": None if row["parent_24_pair"] is None else
                row["parent_24_pair"]["paired_saving_median_ms"],
            "robust_cases": len(row["robust_audit"]),
        }
    print(json.dumps({
        "profile": profile,
        "configs": compact,
        "robust_candidates": result["robust_candidates"],
        "decision": result["decision"],
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
