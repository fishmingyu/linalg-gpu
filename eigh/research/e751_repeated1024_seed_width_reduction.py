"""E751: reduce repeated1024 Krylov seed width after pivoted whitening."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "ef84b742ea4eeb5f1c5ac82eb1f4165b74205361e249f04d9845d36b0a480cda"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e751_repeated1024_seed_width_reduction.json"
ORIGINAL_SOLVER = sub.mixed_repeated_krylov_eigh
ORIGINAL_PARTITION = sub._mixed_1024_repeated_partitioned
ORIGINAL_EIGH = torch.linalg.eigh
WIDTHS = (96, 80, 72)
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919)
BASE_SEED = 770002


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    if current != default:
        raise RuntimeError("default stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def kernel_name(width: int) -> str:
    return f"e751_pivoted_cholesky{width}_rank64"


def kernel_source(width: int) -> str:
    return (
        sub._REPEATED_PIVOT112_RANK64_SOURCE
        .replace(
            sub._REPEATED_PIVOT112_RANK64_NAME,
            kernel_name(width),
        )
        .replace("constexpr int N = 112;", f"constexpr int N = {width};")
    )


@functools.cache
def pivot_kernel(width: int):
    name = kernel_name(width)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(kernel_source(width), name), name)


@torch.no_grad()
def pivot_whiten(spaces: torch.Tensor, width: int) -> torch.Tensor:
    batch, rows, columns = spaces.shape
    if columns != width:
        raise ValueError(f"expected width {width}, got {columns}")
    gram = spaces.mT @ spaces
    pivots = torch.empty((batch, 64), device=spaces.device, dtype=torch.int64)
    lower = torch.empty(
        (batch, 64, 64), device=spaces.device, dtype=spaces.dtype
    )
    pivot_kernel(width).launch(
        (batch, 1, 1), (128, 1, 1), (gram, pivots, lower, batch)
    )
    selected = spaces.gather(
        2, pivots[:, None, :].expand(-1, rows, -1)
    )
    return torch.linalg.solve_triangular(
        lower, selected.mT, upper=False, left=True
    ).mT


def build_solver(width: int):
    source = inspect.getsource(ORIGINAL_SOLVER).replace(
        "def mixed_repeated_krylov_eigh(",
        f"def e751_repeated1024_width{width}(",
        1,
    )
    whitening_anchor = '''    elif n == 1024 and seed_width == 112:
        spaces = _repeated_pivot112_rank64_whiten(spaces)
'''
    whitening_replacement = f'''    elif n == 1024 and seed_width == {width}:
        spaces = _e751_pivot_whiten(spaces, {width})
    elif n == 1024 and seed_width == 112:
        spaces = _repeated_pivot112_rank64_whiten(spaces)
'''
    if source.count(whitening_anchor) != 1:
        raise RuntimeError("whitening anchor changed")
    source = source.replace(whitening_anchor, whitening_replacement, 1)
    correction_anchor = "or (n == 1024 and seed_width == 112))"
    correction_replacement = (
        f"or (n == 1024 and seed_width in (112, {width})))"
    )
    if source.count(correction_anchor) != 1:
        raise RuntimeError("correction anchor changed")
    source = source.replace(
        correction_anchor, correction_replacement, 1
    )
    namespace = dict(sub.__dict__)
    namespace["_e751_pivot_whiten"] = pivot_whiten
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e751_repeated1024_width{width}"]


SOLVERS = {width: build_solver(width) for width in WIDTHS}


def build_partition(width: int):
    source = inspect.getsource(ORIGINAL_PARTITION).replace(
        "def _mixed_1024_repeated_partitioned(",
        f"def e751_partition_width{width}(",
        1,
    )
    anchor = "q, l = mixed_repeated_krylov_eigh(local, seed_width=112)"
    replacement = f"q, l = _e751_solver(local, seed_width={width})"
    if source.count(anchor) != 1:
        raise RuntimeError("partition anchor changed")
    source = source.replace(anchor, replacement, 1)
    namespace = dict(sub.__dict__)
    namespace["_e751_solver"] = SOLVERS[width]
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e751_partition_width{width}"]


PARTITIONS = {width: build_partition(width) for width in WIDTHS}


def matrix_for(rotation=None):
    declared = BASE_SEED if rotation is None else _combine(BASE_SEED, rotation)
    return (
        generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        ),
        declared,
    )


def repeated_mask(matrix: torch.Tensor):
    route_flags, repeated, fast_geometric, stats = (
        sub._e094_fused_n1024_route(matrix)
    )
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    return (
        repeated & ~(dense | clustered),
        route_flags,
        fast_geometric,
    )


def checked(data, output) -> dict:
    checker = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "passed": bool(checker[0] and finite),
    }


def elapsed(function) -> float:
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


def paired(old, new, pairs: int) -> dict:
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@contextlib.contextmanager
def parent_variant(width: int | None):
    sub._mixed_1024_repeated_partitioned = (
        ORIGINAL_PARTITION if width is None else PARTITIONS[width]
    )
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL_PARTITION


@torch.no_grad()
def parent(matrix: torch.Tensor, width: int | None):
    with parent_variant(width):
        return sub.custom_kernel(matrix)


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def mask_indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


@torch.no_grad()
def parent_audit(matrix: torch.Tensor, width: int | None) -> dict:
    keys = row_keys(matrix)
    index_by_key = {key: index for index, key in enumerate(keys)}
    fallback_keys = []

    def eigh_wrapper(local, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (1024, 1024):
            fallback_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    torch.linalg.eigh = eigh_wrapper
    try:
        output = parent(matrix, width)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    unknown = [key for key in fallback_keys if key not in index_by_key]
    if unknown:
        raise RuntimeError(f"unmapped fallback rows: {unknown[:2]}")
    record = checked(matrix, output)
    record["fallback_indices"] = sorted(
        {index_by_key[key] for key in fallback_keys}
    )
    del output
    return record


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    watchdog("startup")
    result = {
        "experiment": "E751 repeated1024 seed-width reduction",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "widths": list(WIDTHS),
        "actual_stage": {},
        "selected_width": None,
        "validation": [],
        "parent_timing": None,
        "decision": "RUNNING",
    }
    actual, actual_declared = matrix_for()
    actual_mask, actual_flags, actual_geometric = repeated_mask(actual)
    local = actual[actual_mask].contiguous()
    result["actual_declared_seed"] = actual_declared
    result["actual_route_flags"] = actual_flags
    result["actual_fast_geometric"] = actual_geometric
    result["actual_repeated_indices"] = mask_indices(actual_mask)
    write_result(result)

    eligible = []
    for width in WIDTHS:
        output = SOLVERS[width](local, seed_width=width)
        correctness = checked(local, output)
        del output
        timing = paired(
            lambda: ORIGINAL_SOLVER(local, seed_width=112),
            lambda width=width: SOLVERS[width](local, seed_width=width),
            24,
        )
        safe = bool(
            correctness["passed"]
            and timing["median_paired_saving_ms"] >= 0.3
        )
        record = {
            "width": width,
            "count": int(local.shape[0]),
            "correctness": correctness,
            "timing": timing,
            "eligible": safe,
        }
        result["actual_stage"][str(width)] = record
        if safe:
            eligible.append(record)
        print(
            f"width={width} strict={correctness['passed']} "
            f"saving={timing['median_paired_saving_ms']:+.6f} "
            f"wins={timing['candidate_wins']}/24 eligible={safe}",
            flush=True,
        )
        watchdog(f"stage_width_{width}")
        write_result(result)

    if not eligible:
        result["decision"] = "NO_GO_NO_SAFE_WIDTH"
        result["submission_sha256_at_finish"] = source_hash()
        write_result(result)
        return
    selected = max(
        eligible,
        key=lambda row: row["timing"]["median_paired_saving_ms"],
    )["width"]
    result["selected_width"] = selected

    all_safe = True
    for rotation in (None, *ROTATIONS):
        matrix, declared = (
            (actual, actual_declared)
            if rotation is None else matrix_for(rotation)
        )
        route_mask, route_flags, fast_geometric = repeated_mask(matrix)
        repeated = matrix[route_mask].contiguous()
        stage_output = SOLVERS[selected](repeated, seed_width=selected)
        stage = checked(repeated, stage_output)
        del stage_output
        production_parent = parent_audit(matrix, None)
        candidate_parent = parent_audit(matrix, selected)
        fallback_equal = (
            production_parent["fallback_indices"]
            == candidate_parent["fallback_indices"]
        )
        safe = bool(
            (route_flags & 16)
            and stage["passed"]
            and production_parent["passed"]
            and candidate_parent["passed"]
            and fallback_equal
        )
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "route_flags": route_flags,
            "fast_geometric": fast_geometric,
            "repeated_count": int(repeated.shape[0]),
            "repeated_indices": mask_indices(route_mask),
            "stage": stage,
            "production_parent": production_parent,
            "candidate_parent": candidate_parent,
            "fallback_masks_equal": fallback_equal,
            "safe": safe,
        }
        result["validation"].append(row)
        all_safe &= safe
        print(
            f"rotation={rotation} count={row['repeated_count']} "
            f"stage={stage['passed']} parent={candidate_parent['passed']} "
            f"fallback={production_parent['fallback_indices']}/"
            f"{candidate_parent['fallback_indices']} safe={safe}",
            flush=True,
        )
        watchdog(f"validation_{rotation}")
        write_result(result)
        if rotation is not None:
            del matrix
        del repeated
        if not safe:
            result["decision"] = "NO_GO_VALIDATION"
            result["first_failure"] = row
            result["submission_sha256_at_finish"] = source_hash()
            write_result(result)
            return

    if all_safe:
        result["parent_timing"] = paired(
            lambda: parent(actual, None),
            lambda: parent(actual, selected),
            24,
        )
    parent_timing = result["parent_timing"]
    go = bool(
        all_safe
        and parent_timing["median_paired_saving_ms"] >= 0.5
        and parent_timing["candidate_wins"] >= 18
    )
    result["decision"] = "GO" if go else "NO_GO_PARENT_TIMING"
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    print(json.dumps({
        "selected_width": selected,
        "parent_timing": parent_timing,
        "decision": result["decision"],
        "submission_sha256_at_finish": result["submission_sha256_at_finish"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
