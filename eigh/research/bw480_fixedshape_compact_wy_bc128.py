"""BW480: fixed-shape compact-WY replay for rankdef/LAPACK n512.

Research-only experiment.  The candidate changes only the launch geometry of
the existing IEEE compact-WY replay for n96/n128 leaves: two 64-column CTAs
become one 128-column CTA.  Panel construction, panel order, masked reflector
support, FP32 arithmetic, and every algorithmic checkpoint are unchanged.
``submission.py`` is never edited.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
ROTATIONS = (17, 5907, 99173, 20260703)
SPECS = {
    "rankdef512": (770003, "rankdef", 96),
    "lapack512": (780001, "lapack_dense_even_spectrum", 128),
}
ORIGINAL_REPLAY = sub._tensor_wy_backtransform_saved_


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(route: str, combined_seed: int | None = None) -> torch.Tensor:
    declared, case, _ = SPECS[route]
    seed = benchmark_input_seed(declared) if combined_seed is None else combined_seed
    return generate_input(640, 512, 0, seed, case)


@torch.no_grad()
def replay_bc128(vectors: torch.Tensor, saved: torch.Tensor) -> torch.Tensor:
    """Production compact-WY math with one 128-column CTA for n96/n128."""
    batch, n, _ = vectors.shape
    if n not in (96, 128):
        return ORIGINAL_REPLAY(vectors, saved)
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=4,
        num_stages=2,
    )
    for panel_id in range(panel_total - 1, -1, -1):
        panel_start = panel_id * panel_width
        panel_count = min(panel_width, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (batch, triton.cdiv(n, 128))
        ](
            vectors,
            saved,
            triangular,
            n,
            active_start,
            panel_rows,
            n * n,
            panel_start * n + active_start,
            n,
            panel_count,
            0,
            panel_total * panel_width * panel_width,
            panel_id * panel_width * panel_width,
            panel_width=panel_width,
            masked_support=True,
            projection_stages=1,
            block_rows=32,
            block_cols=128,
            use_tf32=False,
            num_warps=4,
            num_stages=1,
        )
    return vectors


@contextmanager
def patched(candidate: bool):
    sub._tensor_wy_backtransform_saved_ = (
        replay_bc128 if candidate else ORIGINAL_REPLAY
    )
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL_REPLAY


@torch.no_grad()
def raw_call(route: str, matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        if route == "rankdef512":
            return sub._rankdef_eigh_512_guarded(matrix)
        return sub._lapack_even_guarded_fast(matrix)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired(functions: dict[str, object], pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            clear_l2_cache()
            value, output = elapsed(functions[name])
            samples[name].append(value)
            local[name] = value
            del output
        savings.append(local["production"] - local["candidate"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "independent_reduction_fraction": 1.0 - candidate / production,
        "paired_saving_median_ms": statistics.median(savings),
        "paired_reduction_fraction": (
            statistics.median(savings) / production
        ),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def capture_replay(route: str, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    target_n = SPECS[route][2]
    captures = []

    def wrapper(vectors: torch.Tensor, saved: torch.Tensor):
        if vectors.shape[-1] == target_n:
            captures.append((vectors.detach().clone(), saved.detach().clone()))
        return ORIGINAL_REPLAY(vectors, saved)

    sub._tensor_wy_backtransform_saved_ = wrapper
    try:
        output = sub.custom_kernel(matrix)
        del output
        torch.cuda.synchronize()
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL_REPLAY
    if not captures:
        raise RuntimeError(f"no n{target_n} replay captured for {route}")
    return max(captures, key=lambda item: item[0].shape[0])


class PhaseRecorder:
    def __init__(self):
        self.iteration = -1
        self.events = defaultdict(lambda: defaultdict(list))

    def wrap(self, name: str, function):
        def measured(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = function(*args, **kwargs)
            end.record()
            self.events[name][self.iteration].append((begin, end))
            return output

        return measured

    def summary(self, repeats: int) -> dict:
        torch.cuda.synchronize()
        result = {}
        for name, grouped in self.events.items():
            sums = []
            counts = []
            calls = []
            for iteration in range(repeats):
                values = [
                    begin.elapsed_time(end)
                    for begin, end in grouped.get(iteration, [])
                ]
                sums.append(sum(values))
                counts.append(len(values))
                calls.extend(values)
            result[name] = {
                "median_sum_per_parent_ms": statistics.median(sums),
                "median_call_ms": statistics.median(calls) if calls else 0.0,
                "counts_per_parent": counts,
            }
        return result


def phase_names(route: str) -> tuple[str, ...]:
    if route == "rankdef512":
        return (
            "_rankdef_cqr128",
            "_rankdef_cqr192",
            "_rankdef_cqr96",
            "_rankdef_positive384_root_split_one_sided",
            "_rankdef_positive192_child_split_one_sided",
            "_e204_rankdef_n96_eigh",
            "_rankdef_positive384_fast",
            "_e204_certify_rankdef512_output",
            "_tensor_wy_backtransform_saved_",
        )
    return (
        "reuse_zero_root_split",
        "_lapack_active256_complete",
        "_lapack_even_child_one_sided256",
        "_lapack_child_cqr128",
        "_e196_lapack_n128_leaf_eigh",
        "lapack_even_manual",
        "_lapack_even_guarded_fast",
        "_certify_eigh_output",
        "_tensor_wy_backtransform_saved_",
    )


@torch.no_grad()
def profile_route(route: str, matrix: torch.Tensor, repeats: int = 5) -> dict:
    for _ in range(2):
        output = sub.custom_kernel(matrix)
        del output
    torch.cuda.synchronize()
    recorder = PhaseRecorder()
    originals = {}
    names = phase_names(route)
    for name in names:
        original = getattr(sub, name)
        originals[name] = original
        setattr(sub, name, recorder.wrap(name, original))
    parent_samples = []
    try:
        for iteration in range(repeats):
            recorder.iteration = iteration
            clear_l2_cache()
            value, output = elapsed(lambda: sub.custom_kernel(matrix))
            parent_samples.append(value)
            del output
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    return {
        "parent_median_ms": statistics.median(parent_samples),
        "parent_samples_ms": parent_samples,
        "inclusive_nested_phases": recorder.summary(repeats),
        "note": "inclusive nested events; phase rows are not additive",
    }


def output_difference(left, right) -> dict:
    left_q, left_l = left
    right_q, right_l = right
    return {
        "vectors_max_abs": float((left_q - right_q).abs().amax()),
        "values_max_abs": float((left_l - right_l).abs().amax()),
        "vectors_bitwise_equal": bool(torch.equal(left_q, right_q)),
        "values_bitwise_equal": bool(torch.equal(left_l, right_l)),
    }


def traced_parent(matrix: torch.Tensor, candidate: bool):
    original = sub.torch.linalg.eigh
    shapes = []

    def wrapper(data, *args, **kwargs):
        shapes.append(list(data.shape))
        return original(data, *args, **kwargs)

    sub.torch.linalg.eigh = wrapper
    try:
        output = parent_call(matrix, candidate)
    finally:
        sub.torch.linalg.eigh = original
    return output, shapes


@torch.no_grad()
def audit_case(route: str, label: str, matrix: torch.Tensor) -> dict:
    production_raw = raw_call(route, matrix, False)
    candidate_raw = raw_call(route, matrix, True)
    raw_check = check_implementation(matrix, candidate_raw)
    production_parent, production_shapes = traced_parent(matrix, False)
    candidate_parent, candidate_shapes = traced_parent(matrix, True)
    parent_check = check_implementation(matrix, candidate_parent)
    return {
        "label": label,
        "raw_checker": [bool(raw_check[0]), raw_check[1]],
        "parent_checker": [bool(parent_check[0]), parent_check[1]],
        "raw_difference": output_difference(production_raw, candidate_raw),
        "parent_difference": output_difference(
            production_parent, candidate_parent
        ),
        "production_torch_eigh_shapes": production_shapes,
        "candidate_torch_eigh_shapes": candidate_shapes,
        "guard_call_shapes_equal": production_shapes == candidate_shapes,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-repeats", type=int, default=5)
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw480_fixedshape_compact_wy_bc128.json",
    )
    args = parser.parse_args()

    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: expected {FROZEN_HASH}, got {before}")
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("BW480 requires the default CUDA stream")

    actual = {route: matrix_for(route) for route in SPECS}
    result = {
        "experiment": "BW480 fixed-shape compact-WY bc128",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
        },
        "candidate": {
            "dimensions": [96, 128],
            "production_block_cols": 64,
            "candidate_block_cols": 128,
            "block_rows": 32,
            "num_warps": 4,
            "precision": "IEEE FP32",
            "semantic_changes": "none; launch geometry only",
        },
        "source_drift_note": (
            "exploration on 1862646e... was discarded after BW481; all "
            "reported evidence was rerun on the frozen 0a181f... source"
        ),
        "profiles": {},
        "stage_ab": {},
        "case_audit": {},
        "parent_32_pair_ab": {},
    }

    for route, matrix in actual.items():
        print(f"profile {route}", flush=True)
        result["profiles"][route] = profile_route(
            route, matrix, args.profile_repeats
        )
        vectors, saved = capture_replay(route, matrix)
        production_stage = lambda v=vectors, s=saved: ORIGINAL_REPLAY(v.clone(), s)
        candidate_stage = lambda v=vectors, s=saved: replay_bc128(v.clone(), s)
        print(f"stage {route}", flush=True)
        stage = paired(
            {"production": production_stage, "candidate": candidate_stage},
            args.stage_pairs,
        )
        baseline_output = production_stage()
        candidate_output = candidate_stage()
        stage["shape"] = list(vectors.shape)
        stage["max_abs_difference"] = float(
            (baseline_output - candidate_output).abs().amax()
        )
        stage["bitwise_equal"] = bool(
            torch.equal(baseline_output, candidate_output)
        )
        result["stage_ab"][route] = stage

    for route, matrix in actual.items():
        cases = [("actual", matrix)]
        declared = SPECS[route][0]
        for rotation in ROTATIONS:
            combined = _combine(declared, rotation)
            cases.append((f"rotation_{rotation}", matrix_for(route, combined)))
        route_rows = []
        for label, case_matrix in cases:
            print(f"audit {route} {label}", flush=True)
            route_rows.append(audit_case(route, label, case_matrix))
        result["case_audit"][route] = route_rows

    for route, matrix in actual.items():
        print(f"parent32 {route}", flush=True)
        result["parent_32_pair_ab"][route] = paired(
            {
                "production": lambda m=matrix: parent_call(m, False),
                "candidate": lambda m=matrix: parent_call(m, True),
            },
            args.parent_pairs,
        )

    all_stage_exact = all(
        row["bitwise_equal"] for row in result["stage_ab"].values()
    )
    all_cases_pass = all(
        row["raw_checker"][0]
        and row["parent_checker"][0]
        and row["raw_difference"]["vectors_bitwise_equal"]
        and row["raw_difference"]["values_bitwise_equal"]
        and row["parent_difference"]["vectors_bitwise_equal"]
        and row["parent_difference"]["values_bitwise_equal"]
        and row["guard_call_shapes_equal"]
        for rows in result["case_audit"].values()
        for row in rows
    )
    parent_ge_half = {
        route: row["paired_reduction_fraction"] >= 0.005
        for route, row in result["parent_32_pair_ab"].items()
    }
    result["gate"] = {
        "stage_bitwise_exact": all_stage_exact,
        "actual_and_four_rotations_raw_parent_guard_pass": all_cases_pass,
        "parent_ge_half_percent": parent_ge_half,
        "passed_any_parent": any(parent_ge_half.values()),
    }
    result["decision"] = (
        "PROMOTE"
        if all_stage_exact and all_cases_pass and any(parent_ge_half.values())
        else "REJECT_INSUFFICIENT_PARENT_GAIN_OR_RAW_GUARD"
    )
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = before != after
    if after != before:
        raise RuntimeError(f"submission changed during BW480: {before} -> {after}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "stage": {
            route: {
                key: value for key, value in row.items()
                if key not in ("samples_ms", "paired_savings_ms")
            }
            for route, row in result["stage_ab"].items()
        },
        "parent": {
            route: {
                key: value for key, value in row.items()
                if key not in ("samples_ms", "paired_savings_ms")
            }
            for route, row in result["parent_32_pair_ab"].items()
        },
        "gate": result["gate"],
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
