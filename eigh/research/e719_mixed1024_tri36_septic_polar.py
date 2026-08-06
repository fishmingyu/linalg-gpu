"""Pair 36 split-four tridiagonal steps with a seventh-order polar repair."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e710_mixed1024_quintic_polar as base
from research import e712_mixed1024_tri_step_sweep_quintic as sweep


sub = base.sub
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL_OWNED = sub._e549_owned_exact1024
ORIGINAL_QUINTIC = base.quintic_polar
ORIGINAL_CANDIDATE = base.candidate_owned
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


@torch.no_grad()
def septic_polar(vectors: torch.Tensor) -> torch.Tensor:
    """Seventh-order inverse-square-root polynomial around Q.T@Q == I."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = vectors.mT @ vectors
        gram2 = gram @ gram
        control = gram2 @ gram
        control.mul_(-5.0 / 16.0)
        control.add_(gram2, alpha=21.0 / 16.0)
        control.add_(gram, alpha=-35.0 / 16.0)
        control.diagonal(dim1=-2, dim2=-1).add_(35.0 / 16.0)
        return vectors @ control
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def candidate_owned(matrix: torch.Tensor):
    previous_solve = sub._e549_tridiag_solve1024
    previous_polar = base.quintic_polar
    sub._e549_tridiag_solve1024 = lambda local: sweep.tri_solve(local, 36)
    base.quintic_polar = septic_polar
    try:
        return ORIGINAL_CANDIDATE(matrix)
    finally:
        base.quintic_polar = previous_polar
        sub._e549_tridiag_solve1024 = previous_solve


@contextmanager
def patched(candidate: bool):
    sub._e549_owned_exact1024 = candidate_owned if candidate else ORIGINAL_OWNED
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def exact(data: torch.Tensor, candidate: bool):
    return candidate_owned(data) if candidate else ORIGINAL_OWNED(data)


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def audit(data: torch.Tensor, candidate: bool) -> dict:
    exact_data = data[base.profile_masks(data)[3]].contiguous()
    exact_output = exact(exact_data, candidate)
    exact_record = {
        "shape": list(exact_data.shape),
        "checker": base.check_implementation(exact_data, exact_output),
        "finite": base.finite(exact_output),
    }
    del exact_output

    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    fallback_keys = []

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            fallback_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched(candidate):
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    if any(key not in index_by_key for key in fallback_keys):
        raise RuntimeError("unmapped fallback row")
    parent_record = {
        "checker": base.check_implementation(data, output),
        "finite": base.finite(output),
        "fallback_indices": sorted({index_by_key[key] for key in fallback_keys}),
    }
    del output
    return {"exact": exact_record, "parent": parent_record}


def elapsed(function) -> float:
    base.clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


@torch.no_grad()
def paired(data: torch.Tensor, use_parent: bool, pairs: int) -> dict:
    local = data if use_parent else data[base.profile_masks(data)[3]].contiguous()
    runner = parent if use_parent else exact
    production = lambda: runner(local, False)
    candidate = lambda: runner(local, True)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", production), ("candidate", candidate))
        if index % 2:
            order = tuple(reversed(order))
        durations = {}
        for name, function in order:
            durations[name] = elapsed(function)
            samples[name].append(durations[name])
        savings.append(durations["production"] - durations["candidate"])
        print(
            f"{'parent' if use_parent else 'exact'} {index + 1:02d}/{pairs} "
            f"prod={durations['production']:.6f} cand={durations['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "median_ms": {key: statistics.median(value) for key, value in samples.items()},
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E719 mixed1024 exact31 tri36 plus septic polar",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "cases": [],
    }
    actual = base.matrix_for()
    cases = [("actual", actual)]
    for rotation in base.ROTATIONS:
        cases.append((f"rotation_{rotation}", base.matrix_for(rotation)))
    cases.append(
        (
            "historical_hard_effective_2026792",
            base.generate_input(60, 1024, 2, 2026792, "mixed"),
        )
    )
    all_safe = True
    for label, data in cases:
        production = audit(data, False)
        candidate = audit(data, True)
        fallback_equal = (
            production["parent"]["fallback_indices"]
            == candidate["parent"]["fallback_indices"]
        )
        safe = bool(
            candidate["exact"]["checker"][0]
            and candidate["exact"]["finite"]
            and candidate["parent"]["checker"][0]
            and candidate["parent"]["finite"]
            and fallback_equal
        )
        result["cases"].append(
            {
                "label": label,
                "production": production,
                "candidate": candidate,
                "fallback_mask_equal": fallback_equal,
                "safe": safe,
            }
        )
        all_safe = all_safe and safe
        print(
            f"{label} safe={safe} exact={candidate['exact']['checker']} "
            f"parent={candidate['parent']['checker']} fallback_equal={fallback_equal}",
            flush=True,
        )
    if all_safe:
        result["exact24"] = paired(actual, False, 24)
        result["parent32"] = paired(actual, True, 32)
    timing = result.get("parent32")
    result["gates"] = {
        "strict_finite_fallback_equal_six_cases": all_safe,
        "parent_saving_at_least_0_3_ms": bool(
            timing and timing["median_paired_saving_ms"] >= 0.3
        ),
        "candidate_wins_at_least_20_of_32": bool(
            timing and timing["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO_BROAD_AUDIT" if all(result["gates"].values()) else "NO_GO"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e719_mixed1024_tri36_septic_polar.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "gates": result["gates"]}, indent=2))


if __name__ == "__main__":
    main()
