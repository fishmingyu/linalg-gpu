"""Independent validation and dependency audit for the E544 candidate."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.e542_mixed1024_tri_polar as e542
import submission as sub
from reference import check_implementation, generate_input
from utils import clear_l2_cache


EXPECTED_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
RESULT_PATH = ROOT / "results/bw474_e544_mixed1024_validation.json"
OFFICIAL_DECLARED_SEED = 770002
OFFICIAL_EFFECTIVE_SEED = 770044
E542_EFFECTIVE_SEEDS = tuple(770044 + 104729 * index for index in range(12))
PRIMARY_VARIANT = "steps40_polar1_high"
VARIANTS = {
    "steps40_polar1_high": {
        "tri_steps": 40,
        "polar_steps": 1,
        "polar_precision": "high",
    },
    "steps41_polar1_high": {
        "tri_steps": 41,
        "polar_steps": 1,
        "polar_precision": "high",
    },
    "steps48_polar1_high": {
        "tri_steps": 48,
        "polar_steps": 1,
        "polar_precision": "high",
    },
}
HASHED_RESEARCH_PATHS = (
    "research/e544_candidate.py",
    "research/e542_mixed1024_tri_polar.py",
    "research/e300_exact1024_band32.py",
    "research/e301_sparse_wy1024.py",
    "research/e306_clustered1024_purified.py",
    "research/e436_band1024_cluster_thread_sweep.py",
    "research/e439_sparse_wy1024_tiling.py",
    "research/e444_mixed1024_tuned_owned.py",
)
METRIC_KEYS = (
    "scaled_eigen_residual",
    "scaled_reconstruction_residual",
    "scaled_diagonalization_residual",
    "scaled_orthogonality_residual",
)
CHECKER_GATES = {
    "scaled_eigen_residual": 200.0,
    "scaled_reconstruction_residual": 400.0,
    "scaled_orthogonality_residual": 100.0,
}


e542.sub = sub


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def research_hashes():
    return {
        relative: hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        for relative in HASHED_RESEARCH_PATHS
    }


def parse_metrics(message: str):
    result = {}
    for key in METRIC_KEYS:
        match = re.search(rf"{key}=([0-9.eE+-]+)", message)
        if match is None:
            raise RuntimeError(f"checker message missing {key}: {message}")
        result[key] = float(match.group(1))
    return result


def assert_default_queue():
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default CUDA queue: {current} != {default}")
    return {"current": current, "default": default, "verified": True}


def device_record():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {
        "logical_index": torch.cuda.current_device(),
        "name": props.name,
        "uuid": str(props.uuid),
        "pci_bus_id": f"0x{props.pci_bus_id:02x}",
    }


def make_data(effective_seed: int):
    return generate_input(60, 1024, 2, effective_seed, "mixed")


def route_counts(data):
    dense, repeated, clustered, exact, ranknear, psd = e542.masks(data)
    _, production_repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    production_dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    production_repeated = production_repeated & ~production_dense
    return {
        "candidate": {
            "dense": int(dense.sum().item()),
            "repeated": int(repeated.sum().item()),
            "clustered": int(clustered.sum().item()),
            "exact": int(exact.sum().item()),
            "ranknear_within_exact": int((ranknear & exact).sum().item()),
            "psd_within_exact": int((psd & exact).sum().item()),
        },
        "production": {
            "dense": int(production_dense.sum().item()),
            "repeated": int(production_repeated.sum().item()),
            "xsyev_exact": int((~(production_dense | production_repeated)).sum().item()),
        },
    }


@contextlib.contextmanager
def candidate_settings(variant):
    old_steps = e542.TRI_STEPS
    old_polar_steps = e542.POLAR_STEPS
    old_precision = e542.POLAR_PRECISION
    e542.TRI_STEPS = variant["tri_steps"]
    e542.POLAR_STEPS = variant["polar_steps"]
    e542.POLAR_PRECISION = variant["polar_precision"]
    try:
        yield
    finally:
        e542.TRI_STEPS = old_steps
        e542.POLAR_STEPS = old_polar_steps
        e542.POLAR_PRECISION = old_precision


@torch.no_grad()
def traced_candidate(data, variant, *, track: bool):
    trace = {
        "route_calls": 0,
        "route_shapes": [],
        "dense_calls": [],
        "repeated_calls": [],
        "clustered_calls": [],
        "owned_exact_calls": [],
        "polar_calls": [],
        "xsyev_calls": [],
        "torch_linalg_eigh_shapes": [],
    }
    originals = {
        "route": sub._mixed_1024_repeated_partitioned,
        "dense": sub._dense_1024_specialized,
        "repeated": sub.mixed_repeated_krylov_eigh,
        "xsyev": sub._xsyev_batched_inplace,
        "eigh": torch.linalg.eigh,
        "clustered": e542.clustered1024,
        "owned": e542.owned_exact,
        "polar": e542.polar,
    }

    def route(local, repeated, stats):
        del repeated, stats
        trace["route_calls"] += 1
        if track:
            trace["route_shapes"].append(list(local.shape))
        return e542.candidate(local)

    def dense(local, *args, **kwargs):
        if track:
            trace["dense_calls"].append(list(local.shape))
        return originals["dense"](local, *args, **kwargs)

    def repeated(local, *args, **kwargs):
        if track:
            trace["repeated_calls"].append(list(local.shape))
        return originals["repeated"](local, *args, **kwargs)

    def clustered(local, *args, **kwargs):
        if track:
            trace["clustered_calls"].append(list(local.shape))
        return originals["clustered"](local, *args, **kwargs)

    def owned(local, *args, **kwargs):
        if track:
            trace["owned_exact_calls"].append(list(local.shape))
        return originals["owned"](local, *args, **kwargs)

    def polar(local, *args, **kwargs):
        if track:
            trace["polar_calls"].append(list(local.shape))
        return originals["polar"](local, *args, **kwargs)

    def xsyev(local, *args, **kwargs):
        if track:
            trace["xsyev_calls"].append(list(local.shape))
        return originals["xsyev"](local, *args, **kwargs)

    def eigh(local, *args, **kwargs):
        if track:
            trace["torch_linalg_eigh_shapes"].append(list(local.shape))
        return originals["eigh"](local, *args, **kwargs)

    sub._mixed_1024_repeated_partitioned = route
    sub._dense_1024_specialized = dense
    sub.mixed_repeated_krylov_eigh = repeated
    sub._xsyev_batched_inplace = xsyev
    e542.clustered1024 = clustered
    e542.owned_exact = owned
    e542.polar = polar
    if track:
        torch.linalg.eigh = eigh
    try:
        with candidate_settings(variant):
            output = sub.custom_kernel(data)
    finally:
        sub._mixed_1024_repeated_partitioned = originals["route"]
        sub._dense_1024_specialized = originals["dense"]
        sub.mixed_repeated_krylov_eigh = originals["repeated"]
        sub._xsyev_batched_inplace = originals["xsyev"]
        e542.clustered1024 = originals["clustered"]
        e542.owned_exact = originals["owned"]
        e542.polar = originals["polar"]
        if track:
            torch.linalg.eigh = originals["eigh"]
    trace["unexpected_full_eigh"] = any(
        len(shape) == 3 and shape[-2:] == [1024, 1024]
        for shape in trace["torch_linalg_eigh_shapes"]
    )
    trace["unexpected_xsyev"] = bool(trace["xsyev_calls"])
    return output, trace


@torch.no_grad()
def traced_production(data):
    original_xsyev = sub._xsyev_batched_inplace
    original_route = sub._mixed_1024_repeated_partitioned
    trace = {"route_calls": 0, "route_shapes": [], "xsyev_calls": []}

    def route(local, repeated, stats):
        trace["route_calls"] += 1
        trace["route_shapes"].append(list(local.shape))
        return original_route(local, repeated, stats)

    def xsyev(local, *args, **kwargs):
        trace["xsyev_calls"].append(list(local.shape))
        return original_xsyev(local, *args, **kwargs)

    sub._mixed_1024_repeated_partitioned = route
    sub._xsyev_batched_inplace = xsyev
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._mixed_1024_repeated_partitioned = original_route
        sub._xsyev_batched_inplace = original_xsyev
    return output, trace


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    function()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end))


@torch.no_grad()
def paired(production, candidate, pairs):
    for _ in range(3):
        production()
        candidate()
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    deltas = []
    orders = []
    for pair_index in range(pairs):
        if pair_index % 2 == 0:
            order = "production,candidate"
            p = timed_once(production)
            c = timed_once(candidate)
        else:
            order = "candidate,production"
            c = timed_once(candidate)
            p = timed_once(production)
        production_samples.append(p)
        candidate_samples.append(c)
        deltas.append(c - p)
        orders.append(order)
        print(
            f"pair {pair_index + 1:02d}/{pairs} {order} "
            f"production={p:.6f} candidate={c:.6f} delta={c-p:+.6f}",
            flush=True,
        )
    p_med = statistics.median(production_samples)
    c_med = statistics.median(candidate_samples)
    d_med = statistics.median(deltas)
    return {
        "pairs": pairs,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_candidate_minus_production_ms": deltas,
        "orders": orders,
        "production_median_ms": p_med,
        "candidate_median_ms": c_med,
        "paired_delta_median_ms": d_med,
        "independent_reduction_percent": 100.0 * (p_med - c_med) / p_med,
        "paired_reduction_percent": 100.0 * (-d_med) / p_med,
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
    }


def checker_record(data, variant):
    try:
        output, trace = traced_candidate(data, variant, track=True)
        good, message = check_implementation(data, output)
        metrics = parse_metrics(message) if good else {}
        no_unexpected = bool(
            trace["route_calls"] == 1
            and not trace["unexpected_full_eigh"]
            and not trace["unexpected_xsyev"]
        )
        return {
            "good": bool(good),
            "message": message,
            "metrics": metrics,
            "trace": trace,
            "no_unexpected_repair_or_fallback": no_unexpected,
            "passed": bool(good and no_unexpected),
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "good": False,
            "message": "candidate raised",
            "metrics": {},
            "trace": None,
            "no_unexpected_repair_or_fallback": False,
            "passed": False,
            "error": f"{type(error).__name__}: {error}",
        }


def foreign_gpu_processes(uuid):
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader,nounits",
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 3 or fields[1] != uuid:
            continue
        pid = int(fields[0])
        if pid != os.getpid():
            rows.append({"pid": pid, "uuid": fields[1], "used_memory_mib": fields[2]})
    return rows


def dependency_audit():
    return {
        "validated_constants": {
            "_E544_TRI_STEPS": 40,
            "_E544_POLAR_STEPS": 1,
            "_E544_POLAR_PRECISION": "high",
            "_E544_BAND_CLUSTER": 4,
            "_E544_BAND_THREADS": 1024,
            "_E544_REPLAY_BLOCK_COLS": 32,
            "_E544_REPLAY_WARPS": 2,
            "_E544_FACTOR_WARPS": 2,
        },
        "already_in_submission": {
            "dense_to_band32": "submission.py:19188 (use precision='tf32', save_panels=True)",
            "dense_panel_backtransform": "submission.py:18622 (use precision='highest')",
            "dense_branch": "submission.py:20045 _dense_1024_specialized",
            "repeated_branch": "submission.py:6235 mixed_repeated_krylov_eigh",
            "clustered_dependencies": (
                "submission.py:3368 cholesky_orthonormalize and "
                "submission.py:4576 compact_wy_orthogonalize_1024x384"
            ),
            "cuda_build": "submission.py:461 _fast_nvrtc_compile and :497 _FastCUDAKernel",
            "tridiagonal_source": "submission.py:14661 _TRIDIAG_TWISTED512_SOURCE",
            "band_chase_source": "submission.py:21559 _e184_n512_cluster2_source",
        },
        "research_only_minimal_migration": [
            {
                "production_name": "_e544_tridiag_kernel/_e544_tridiag_solve",
                "source": "research/e300_exact1024_band32.py:23-34,61-71",
                "copy": "source replacements and launch wrapper only; omit back_kernel/band_back/exact/benchmarks",
            },
            {
                "production_name": "_e544_band1024_cluster4_kernel/_e544_band1024_reduce",
                "source": "research/e436_band1024_cluster_thread_sweep.py:23-54",
                "copy": "cluster4 source replacements and 1024-thread launch only",
            },
            {
                "production_name": "_e544_build_factors_kernel/_e544_replay_kernel",
                "source": "research/e301_sparse_wy1024.py:19-142",
                "copy": "the two Triton kernels only",
            },
            {
                "production_name": "_e544_make_factors/_e544_apply_replay/_e544_complete_replay",
                "source": "research/e439_sparse_wy1024_tiling.py:41-84",
                "copy": "runtime allocation/launch wrappers only",
            },
            {
                "production_name": "_e544_clustered1024_eigh",
                "source": "research/e306_clustered1024_purified.py:17-57",
                "copy": "clustered function only; call existing production CQR/compact-WY helpers",
            },
            {
                "production_name": "_e544_polar/_e544_owned_exact/_e544_profile_masks/_e544_mixed1024_partitioned",
                "source": "research/e542_mixed1024_tri_polar.py:25-116",
                "copy": "runtime math/routing only with validated constants frozen locally",
            },
        ],
        "explicitly_not_needed": [
            "research/e444_mixed1024_tuned_owned.py (E542 does not import final_newton)",
            "research/e300 back_kernel/band_back/exact",
            "research/e439 exact35/tridiag/reduce imports and main/timing code",
            "all reference, benchmark_inputs, tmp_mixed1024_owned, and utils imports",
        ],
        "current_production_difference": {
            "routing": "production dense/repeated/xsyev-exact; candidate dense/repeated/clustered/B32-exact",
            "exact_backend": "production _xsyev_batched_inplace versus TF32 dense->B32 + cluster4 chase + custom tridiagonal solve + polar + sparse replay",
            "repeated": "candidate recomputes Rayleigh values and sorts after Newton; production retains Krylov values",
            "dense": "same mixed-safe _dense_1024_specialized default leaf callback",
        },
        "minimal_route_local_hook": (
            "at submission.py:22890-22893, replace only the route_flags&16 call "
            "with return _e544_mixed1024_partitioned(data, repeated_profile, "
            "route_stats); do not alter shared dense1024, mixed512, or E503 helpers"
        ),
        "return_contract": (
            "every migrated runtime helper and the route hook use (vectors, values) "
            "== (q, l); do not copy torch.linalg.eigh's (values, vectors) order or "
            "the current xsyev in-place transpose/scatter convention"
        ),
        "standalone_risks": [
            "e544_candidate dynamically imports a second submission module and swaps sys.modules; never copy that wrapper",
            "research imports are unavailable in a standalone submission; migrate only the listed definitions",
            "use unique _e544 CUDA kernel symbols/cache keys and production @memo, not functools.cache",
            "keep fixed n1024 tensor layouts, cluster4/1024-thread launch, and replay 32/2/2 exactly",
            "restore torch matmul precision with try/finally around polar/repeated/clustered phases",
            "boolean subgroup writes must preserve original batch order and contiguous inputs",
        ],
        "wrapper_not_self_contained": True,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"submission changed: {source_hash()}")
    queue = assert_default_queue()
    device = device_record()
    actual = make_data(OFFICIAL_EFFECTIVE_SEED)
    counts = route_counts(actual)
    production_output, production_trace = traced_production(actual)
    production_good, production_message = check_implementation(actual, production_output)

    exact_mask = e542.masks(actual)[3]
    exact_data = actual[exact_mask].contiguous()
    step_screens = {}
    for variant_name, variant in VARIANTS.items():
        record = checker_record(actual, variant)
        record["pinned_settings"] = dict(variant)
        with candidate_settings(variant):
            exact_output = e542.owned_exact(exact_data)
            exact_good, exact_message = check_implementation(exact_data, exact_output)
            samples = [
                timed_once(lambda: e542.owned_exact(exact_data))
                for _ in range(8)
            ]
        record["exact_subgroup"] = {
            "shape": list(exact_data.shape),
            "good": bool(exact_good),
            "message": exact_message,
            "metrics": parse_metrics(exact_message) if exact_good else {},
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
        }
        step_screens[variant_name] = record
        print(
            f"variant={variant_name} parent={record['passed']} exact={exact_good} "
            f"exact_median={statistics.median(samples):.6f} "
            f"{record['message']}",
            flush=True,
        )

    primary = step_screens[PRIMARY_VARIANT]
    gated_fractions = [
        primary["metrics"][key] / gate
        for key, gate in CHECKER_GATES.items()
    ] if primary["passed"] else [float("inf")]
    primary_margin_safe = max(gated_fractions) < 0.90
    if primary["passed"] and primary["exact_subgroup"]["good"] and primary_margin_safe:
        selected_variant = PRIMARY_VARIANT
        selection_reason = (
            "validated E544 steps40/polar1/high passes actual without fallback "
            "and uses <90% of every checker gate"
        )
    else:
        selected_variant = None
        selection_reason = "reject current E544 variant; nearby variants are comparison-only"

    result = {
        "experiment": "BW474",
        "created_unix": time.time(),
        "submission_sha256_before": source_hash(),
        "research_sha256_before": research_hashes(),
        "device": device,
        "queue": queue,
        "official_seed_semantics": {
            "declared_seed": OFFICIAL_DECLARED_SEED,
            "effective_seed": OFFICIAL_EFFECTIVE_SEED,
            "evaluator_increment": 42,
            "e542_seed_list_interpretation": "stored values are effective seeds; declared seed is effective-42",
        },
        "route_counts_actual": counts,
        "production": {
            "trace": production_trace,
            "good": bool(production_good),
            "message": production_message,
        },
        "e544_code_mismatch_audit": {
            "e542_default_steps": 48,
            "e542_default_polar_steps": 1,
            "e542_default_polar_precision": "highest",
            "e544_wrapper_steps": 42,
            "e544_wrapper_polar_steps": 2,
            "e544_wrapper_polar_precision": "high",
            "validated_pin_is_independent_of_current_wrapper": True,
        },
        "step_screens_actual": step_screens,
        "primary_variant": PRIMARY_VARIANT,
        "selected_variant": selected_variant,
        "selected_settings": VARIANTS[selected_variant] if selected_variant else None,
        "selection_reason": selection_reason,
        "dependency_audit": dependency_audit(),
        "rotations": [],
        "performance": None,
        "submission_modified": False,
    }
    if selected_variant is None:
        result["decision"] = "REJECT_NO_CORRECT_STEP_VARIANT"
        result["submission_sha256_after"] = source_hash()
        result["research_sha256_after"] = research_hashes()
        result["research_hashes_unchanged"] = (
            result["research_sha256_before"] == result["research_sha256_after"]
        )
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    worst = {
        key: {"value": step_screens[selected_variant]["metrics"][key], "case": "official_actual"}
        for key in METRIC_KEYS
    }
    all_pass = True
    for index, effective_seed in enumerate(E542_EFFECTIVE_SEEDS):
        declared_seed = effective_seed - 42
        data = make_data(effective_seed)
        record = checker_record(data, VARIANTS[selected_variant])
        record["pinned_settings"] = dict(VARIANTS[selected_variant])
        row = {
            "index": index,
            "declared_seed": declared_seed,
            "effective_seed": effective_seed,
            "route_counts": route_counts(data),
            **record,
        }
        result["rotations"].append(row)
        print(
            f"rotation {index + 1:02d}/12 declared={declared_seed} "
            f"effective={effective_seed} passed={record['passed']} "
            f"{record['message']}",
            flush=True,
        )
        if not record["passed"]:
            all_pass = False
            break
        for key, value in record["metrics"].items():
            if value > worst[key]["value"]:
                worst[key] = {"value": value, "case": f"effective_seed_{effective_seed}"}
        del data
    result["rotation_summary"] = {
        "passed": all_pass and len(result["rotations"]) == 12,
        "passed_count": sum(row["passed"] for row in result["rotations"]),
        "required": 12,
        "worst_metrics": worst,
        "checker_gate_margins": {
            key: {
                "gate": gate,
                "worst": worst[key]["value"],
                "remaining": gate - worst[key]["value"],
                "fraction_used": worst[key]["value"] / gate,
                "case": worst[key]["case"],
            }
            for key, gate in CHECKER_GATES.items()
        },
    }
    if not result["rotation_summary"]["passed"]:
        result["decision"] = "REJECT_ROTATION_OR_FALLBACK"
        result["submission_sha256_after"] = source_hash()
        result["research_sha256_after"] = research_hashes()
        result["research_hashes_unchanged"] = (
            result["research_sha256_before"] == result["research_sha256_after"]
        )
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    foreign = foreign_gpu_processes(device["uuid"])
    if foreign:
        raise RuntimeError(f"GPU2 not exclusive: {foreign}")
    result["foreign_gpu_processes_before_timing"] = foreign
    result["performance"] = paired(
        lambda: sub.custom_kernel(actual),
        lambda: traced_candidate(actual, VARIANTS[selected_variant], track=False)[0],
        32,
    )
    gate = bool(
        result["performance"]["paired_reduction_percent"] >= 0.5
        and result["performance"]["independent_reduction_percent"] >= 0.0
    )
    margins_safe = all(
        item["fraction_used"] < 0.90
        for item in result["rotation_summary"]["checker_gate_margins"].values()
    )
    result["parent_gate_percent"] = 0.5
    result["parent_gate_passed"] = gate
    result["margin_safe_below_90_percent_of_gates"] = margins_safe
    result["decision"] = (
        "PROMOTE_ROUTE_LOCAL_DEPENDENCY_MIGRATION_AUDIT"
        if gate and margins_safe
        else "REJECT_PARENT_GATE_OR_DANGEROUS_MARGIN"
    )
    result["submission_sha256_after"] = source_hash()
    result["research_sha256_after"] = research_hashes()
    result["research_hashes_unchanged"] = (
        result["research_sha256_before"] == result["research_sha256_after"]
    )
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "result": str(RESULT_PATH),
                "selected_variant": selected_variant,
                "rotation_summary": result["rotation_summary"],
                "performance": result["performance"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
