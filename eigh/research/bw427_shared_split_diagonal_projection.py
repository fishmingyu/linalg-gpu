"""BW427: diagonal-only Rayleigh projection in the shared spectral split.

The dense1024, dense2048, and nearrank1024 parents all spend substantial time
inside ``spectral_split_fast_cholesky``.  Its final projection currently forms
the complete similarity transform ``B.T @ A @ B`` and immediately discards
the two off-diagonal blocks.  This research-only candidate forms the two
diagonal blocks directly while preserving the existing GEMM association:

    (B0.T @ A) @ B0, (B1.T @ A) @ B1

That reduces this phase from 2*n^3 to 1.5*n^3 multiply-adds and keeps the work
in Blackwell tensor-core GEMMs.  The script creates the candidate from the
current submission source at runtime, patches only Python function bindings,
and never edits ``submission.py``.

Outputs include a nested stage ledger, cold paired parent timings, official
checker results, and a Markdown ledger summary.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import json
import statistics
from pathlib import Path
from typing import Any, Callable, Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("dense1024", 60, 1024, 2, 75342, "dense"),
    ("dense2048", 8, 2048, 1, 224466, "dense"),
    ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
)

PROFILE_NAMES = (
    "_dense_1024_specialized",
    "_guarded_large_eigh",
    "_nearrank1024_eigh",
    "dense512_manual_eigh",
    "spectral_split_eigh_2048",
    "nearrank1024_qr_candidate",
    "nearrank_positive768_candidate",
    "spectral_split_fast_cholesky",
    "cholesky_orthonormalize",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "compact_wy_orthogonalize_1024x384",
    "_large_dense_owned_exact512_no_repair",
    "_e208_dense1024_leaf_eigh",
    "_e204_rankdef_n96_eigh",
    "dense_to_band32",
    "_e214_band32_to_tridiagonal_n512",
    "_e243_band32_sparse_wy_replay",
    "_tensor_wy_backtransform_saved_",
    "dense_panel_backtransform",
)

STAGE_GROUPS = {
    "shared_spectral_split": ("spectral_split_fast_cholesky",),
    "cqr": (
        "cholesky_orthonormalize",
        "_e084_cholesky_orthonormalize512",
        "_e084_cholesky_orthonormalize256",
        "compact_wy_orthogonalize_1024x384",
    ),
    "leaf_complete": (
        "_large_dense_owned_exact512_no_repair",
        "_e208_dense1024_leaf_eigh",
        "_e204_rankdef_n96_eigh",
    ),
    "dense_to_band": ("dense_to_band32",),
    "band_to_tridiagonal": ("_e214_band32_to_tridiagonal_n512",),
    "leaf_reflector_replay": (
        "_e243_band32_sparse_wy_replay",
        "_tensor_wy_backtransform_saved_",
        "dense_panel_backtransform",
    ),
}


def build_candidate() -> Callable[..., Any]:
    source = inspect.getsource(sub.spectral_split_fast_cholesky)
    old_name = "def spectral_split_fast_cholesky("
    new_name = "def _bw427_diagonal_split_projection("
    if source.count(old_name) != 1:
        raise RuntimeError("spectral split function declaration changed")
    source = source.replace(old_name, new_name, 1)
    baseline = '''    split_basis = torch.cat((low, high), dim=-1)
    transformed = split_basis.mT @ matrix @ split_basis
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
    ).contiguous()
    return split_basis, children
'''
    candidate = '''    split_basis = torch.cat((low, high), dim=-1)
    low_basis = split_basis[:, :, :rank]
    high_basis = split_basis[:, :, rank:]
    low_child = (low_basis.mT @ matrix) @ low_basis
    high_child = (high_basis.mT @ matrix) @ high_basis
    children = torch.cat((low_child, high_child), dim=0).contiguous()
    return split_basis, children
'''
    if source.count(baseline) != 1:
        raise RuntimeError("spectral split projection template changed")
    source = source.replace(baseline, candidate, 1)
    exec(compile(source, __file__, "exec"), sub.__dict__)
    function = sub.__dict__.pop("_bw427_diagonal_split_projection")
    return function


CANDIDATE = build_candidate()


@contextlib.contextmanager
def candidate_binding(enabled: bool) -> Iterator[None]:
    original = sub.spectral_split_fast_cholesky
    if enabled:
        sub.spectral_split_fast_cholesky = CANDIDATE
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = original


@contextlib.contextmanager
def nested_profiler(records: list[dict[str, Any]]) -> Iterator[None]:
    originals: dict[str, Callable[..., Any]] = {}
    stack: list[int] = []
    for name in PROFILE_NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            record_id = len(records)
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            record = {
                "id": record_id,
                "parent_id": stack[-1] if stack else None,
                "depth": len(stack),
                "name": __name,
                "shape": shape,
                "start": torch.cuda.Event(enable_timing=True),
                "end": torch.cuda.Event(enable_timing=True),
            }
            records.append(record)
            stack.append(record_id)
            record["start"].record()
            try:
                return __original(*args, **kwargs)
            finally:
                record["end"].record()
                stack.pop()

        setattr(sub, name, wrapped)
    try:
        yield
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)


def finalize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    children: dict[int, list[int]] = {}
    for record in records:
        parent = record["parent_id"]
        if parent is not None:
            children.setdefault(parent, []).append(record["id"])
        record["inclusive_ms"] = record["start"].elapsed_time(record["end"])
    by_id = {record["id"]: record for record in records}
    for record in records:
        child_ms = sum(
            by_id[child]["inclusive_ms"] for child in children.get(record["id"], [])
        )
        record["exclusive_ms"] = max(0.0, record["inclusive_ms"] - child_ms)
        del record["start"], record["end"]

    aggregate: dict[str, dict[str, Any]] = {}
    for record in records:
        row = aggregate.setdefault(
            record["name"],
            {"calls": 0, "inclusive_ms": 0.0, "exclusive_ms": 0.0, "shapes": []},
        )
        row["calls"] += 1
        row["inclusive_ms"] += record["inclusive_ms"]
        row["exclusive_ms"] += record["exclusive_ms"]
        if record["shape"] not in row["shapes"]:
            row["shapes"].append(record["shape"])
    groups = {}
    for group, names in STAGE_GROUPS.items():
        groups[group] = {
            "inclusive_ms": sum(
                aggregate.get(name, {}).get("inclusive_ms", 0.0) for name in names
            ),
            "calls": sum(aggregate.get(name, {}).get("calls", 0) for name in names),
            "members": list(names),
        }
    return {"calls": records, "aggregate": aggregate, "groups": groups}


@torch.no_grad()
def profiled_parent(matrix: torch.Tensor, candidate: bool) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    clear_l2_cache()
    total_start = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    with candidate_binding(candidate):
        with nested_profiler(records):
            total_start.record()
            output = sub.custom_kernel(matrix)
            total_end.record()
    total_end.synchronize()
    checker = check_implementation(matrix, output)
    del output
    return {
        "variant": "diagonal_only" if candidate else "production",
        "total_ms": total_start.elapsed_time(total_end),
        "checker": {"passed": bool(checker[0]), "message": checker[1]},
        "ledger": finalize_records(records),
    }


def elapsed(matrix: torch.Tensor, candidate: bool) -> float:
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with candidate_binding(candidate):
        output = sub.custom_kernel(matrix)
    end.record()
    end.synchronize()
    duration = start.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired_parent(matrix: torch.Tensor, pairs: int) -> dict[str, Any]:
    for _ in range(2):
        with candidate_binding(False):
            sub.custom_kernel(matrix)
        with candidate_binding(True):
            sub.custom_kernel(matrix)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "production"
            sample = elapsed(matrix, candidate)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_ms,
        "speedup": production / candidate_ms,
        "reduction_percent": 100.0 * (1.0 - candidate_ms / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


def markdown_ledger(result: dict[str, Any]) -> str:
    lines = [
        "# BW427 shared-stage ledger",
        "",
        "All times are CUDA-event milliseconds on real benchmark inputs. "
        "Stage values are inclusive and can overlap through nesting.",
        "",
        "| Parent | Variant | Total | Spectral split | CQR | Leaf | "
        "Dense→band | Band→tri | Leaf replay | Checker |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, case in result["cases"].items():
        for key in ("production_profile", "candidate_profile"):
            profile = case[key]
            groups = profile["ledger"]["groups"]
            lines.append(
                "| {label} | {variant} | {total:.3f} | {split:.3f} | "
                "{cqr:.3f} | {leaf:.3f} | {dense:.3f} | {tri:.3f} | "
                "{replay:.3f} | {check} |".format(
                    label=label,
                    variant=profile["variant"],
                    total=profile["total_ms"],
                    split=groups["shared_spectral_split"]["inclusive_ms"],
                    cqr=groups["cqr"]["inclusive_ms"],
                    leaf=groups["leaf_complete"]["inclusive_ms"],
                    dense=groups["dense_to_band"]["inclusive_ms"],
                    tri=groups["band_to_tridiagonal"]["inclusive_ms"],
                    replay=groups["leaf_reflector_replay"]["inclusive_ms"],
                    check="PASS" if profile["checker"]["passed"] else "FAIL",
                )
            )
    lines.extend(
        [
            "",
            "## Cold paired parent result",
            "",
            "| Parent | Production | Candidate | Reduction | Speedup | Gate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, case in result["cases"].items():
        timing = case["paired_parent"]
        gate = case["gate"]
        lines.append(
            f"| {label} | {timing['production_median_ms']:.3f} | "
            f"{timing['candidate_median_ms']:.3f} | "
            f"{timing['reduction_percent']:.2f}% | {timing['speedup']:.4f} | "
            f"{'PASS' if gate else 'FAIL'} |"
        )
    lines.extend(
        [
            "",
            "Candidate: diagonal-only Rayleigh child projection. It avoids "
            "the two discarded cross blocks and does not change split, CQR, "
            "leaf, or backtransform mathematics.",
            "",
            f"Decision: {result['decision']}",
            "",
        ]
    )
    return "\n".join(lines)


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError(
            f"BW427 requires default stream, got {current_stream} != {default_stream}"
        )
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "visible_device_index": torch.cuda.current_device(),
        "stream": {"current": current_stream, "default": default_stream},
        "candidate": {
            "name": "diagonal_only_rayleigh_child_projection",
            "baseline_flops_factor": 2.0,
            "candidate_flops_factor": 1.5,
            "theoretical_projection_flop_reduction_percent": 25.0,
            "preserves_gemm_association": True,
            "discarded_cross_blocks_materialized": False,
            "blackwell_path": "PyTorch BF32/TF32 tensor-core rectangular GEMMs",
        },
        "excluded_closed_bw410_417": [
            "explicit tcgen05 small GEMM",
            "band512 cluster16",
            "TMA reflector replay",
            "band512 t256",
            "compact-WY maxnreg/resource sweep",
            "TMA symmetric update",
        ],
        "pairs": pairs,
        "cases": {},
        "submission_modified": False,
    }
    gates = []
    for label, batch, n, cond, declared_seed, case in CASES:
        matrix = generate_input(
            batch, n, cond, benchmark_input_seed(declared_seed), case
        )
        # Warm lazy CUDA/library state before instrumented ledgers.
        with candidate_binding(False):
            sub.custom_kernel(matrix)
        with candidate_binding(True):
            sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        production_profile = profiled_parent(matrix, False)
        candidate_profile = profiled_parent(matrix, True)
        timing = paired_parent(matrix, pairs)
        gate = bool(
            candidate_profile["checker"]["passed"]
            and timing["speedup"] >= 1.03
        )
        gates.append(gate)
        row = {
            "declared_seed": declared_seed,
            "actual_seed": benchmark_input_seed(declared_seed),
            "shape": [batch, n, n],
            "case": case,
            "production_profile": production_profile,
            "candidate_profile": candidate_profile,
            "paired_parent": timing,
            "gate": gate,
        }
        result["cases"][label] = row
        print(
            label,
            "checker=",
            candidate_profile["checker"]["passed"],
            "speedup=",
            timing["speedup"],
            "split baseline/candidate=",
            production_profile["ledger"]["groups"]["shared_spectral_split"]["inclusive_ms"],
            candidate_profile["ledger"]["groups"]["shared_spectral_split"]["inclusive_ms"],
            flush=True,
        )
        del matrix

    result["summary"] = {
        "checker_all": all(
            row["candidate_profile"]["checker"]["passed"]
            for row in result["cases"].values()
        ),
        "all_parent_gates_3pct": all(gates),
        "passed_parent_gates": sum(gates),
        "required_parent_gates": len(gates),
    }
    if result["summary"]["all_parent_gates_3pct"]:
        result["decision"] = "promote: all shared parents passed checker and >=3%"
    else:
        result["decision"] = (
            "close: diagonal-only projection did not clear checker+3% on all "
            "three shared parents"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw427_shared_split_diagonal_projection.json",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ROOT / "research" / "bw427_shared_stage_ledger.md",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW427 requires at least seven cold AB/BA pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.ledger.write_text(markdown_ledger(result), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"wrote {args.output} and {args.ledger}", flush=True)


if __name__ == "__main__":
    main()
