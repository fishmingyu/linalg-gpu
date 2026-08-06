"""E758: ablate repeated1024 Sylvester and final tensor Newton steps."""

from __future__ import annotations

import contextlib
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


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e758_repeated1024_postprocess_ablation.json"
ORIGINAL_SOLVER = sub.mixed_repeated_krylov_eigh
ORIGINAL_PARTITION = sub._mixed_1024_repeated_partitioned
BASE_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919)
VARIANTS = {
    "A_skip_sylvester_keep_newton": (False, True),
    "B_keep_sylvester_skip_newton": (True, False),
    "C_skip_both": (False, False),
}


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


SYLVESTER = '''        projected = vectors.mT @ (data @ vectors)
        projected = 0.5 * (projected + projected.mT)
        group = torch.arange(n, device=data.device) // width
        cross_group = group[:, None] != group[None, :]
        delta = values[:, None, :] - values[:, :, None]
        safe_delta = torch.where(cross_group[None], delta, 1.0)
        rotation = torch.where(
            cross_group[None], projected / safe_delta, 0.0
        )
        rotation = 0.5 * (rotation - rotation.mT)
        vectors = vectors + vectors @ rotation
'''

NEWTON = '''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
'''


def build_solver(label: str, keep_sylvester: bool, keep_newton: bool):
    source = inspect.getsource(ORIGINAL_SOLVER).replace(
        "def mixed_repeated_krylov_eigh(",
        f"def e758_{label}(",
        1,
    )
    combined_condition = '''    if ((n == 512 and seed_width == 40)
            or (n == 1024 and seed_width == 112)):
'''
    n512_condition = '''    if n == 512 and seed_width == 40:
'''
    if source.count(combined_condition) != 1:
        raise RuntimeError("combined correction anchor changed")
    # Preserve the complete production correction for n512.  Only a second,
    # explicitly n1024 branch below is ablated.
    source = source.replace(combined_condition, n512_condition, 1)
    tail_anchor = '''    torch.set_float32_matmul_precision(previous)
    return vectors, values
'''
    if source.count(tail_anchor) != 1:
        raise RuntimeError("solver tail anchor changed")
    operations = ""
    if keep_sylvester or keep_newton:
        operations += '''    if n == 1024 and seed_width == 112:
        torch.set_float32_matmul_precision("high")
'''
        if keep_sylvester:
            operations += SYLVESTER
        if keep_newton:
            operations += NEWTON
    source = source.replace(tail_anchor, operations + tail_anchor, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e758_{label}"]


SOLVERS = {
    label: build_solver(label, keep_sylvester, keep_newton)
    for label, (keep_sylvester, keep_newton) in VARIANTS.items()
}


def build_partition(label: str):
    source = inspect.getsource(ORIGINAL_PARTITION).replace(
        "def _mixed_1024_repeated_partitioned(",
        f"def e758_partition_{label}(",
        1,
    )
    anchor = "q, l = mixed_repeated_krylov_eigh(local, seed_width=112)"
    replacement = "q, l = _e758_solver(local, seed_width=112)"
    if source.count(anchor) != 1:
        raise RuntimeError("partition anchor changed")
    source = source.replace(anchor, replacement, 1)
    namespace = dict(sub.__dict__)
    namespace["_e758_solver"] = SOLVERS[label]
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e758_partition_{label}"]


PARTITIONS = {label: build_partition(label) for label in VARIANTS}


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
    return repeated & ~(dense | clustered), route_flags, fast_geometric


def mask_indices(mask: torch.Tensor) -> list[int]:
    return [int(value) for value in torch.nonzero(mask)[:, 0].cpu().tolist()]


def checked(data: torch.Tensor, output) -> dict:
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


def safe_call(function, data) -> dict:
    try:
        output = function()
        record = checked(data, output)
        record["error"] = None
        del output
        return record
    except Exception as exception:
        torch.cuda.synchronize()
        return {
            "checker": [False, "raised before checker"],
            "finite": False,
            "passed": False,
            "error": repr(exception),
        }


@contextlib.contextmanager
def parent_variant(label: str | None):
    sub._mixed_1024_repeated_partitioned = (
        ORIGINAL_PARTITION if label is None else PARTITIONS[label]
    )
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL_PARTITION


@torch.no_grad()
def parent(matrix: torch.Tensor, label: str | None):
    with parent_variant(label):
        return sub.custom_kernel(matrix)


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
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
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


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    watchdog("startup")
    result = {
        "experiment": "E758 repeated1024 fixed-postprocess ablation",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "variants": {},
        "decision": "RUNNING",
    }
    actual, actual_declared = matrix_for()
    actual_mask, actual_flags, actual_geometric = repeated_mask(actual)
    actual_repeated = actual[actual_mask].contiguous()
    result["actual"] = {
        "declared_seed": actual_declared,
        "route_flags": actual_flags,
        "fast_geometric": actual_geometric,
        "repeated_count": int(actual_repeated.shape[0]),
        "repeated_indices": mask_indices(actual_mask),
        "production_stage": safe_call(
            lambda: ORIGINAL_SOLVER(actual_repeated, seed_width=112),
            actual_repeated,
        ),
        "production_parent": safe_call(
            lambda: parent(actual, None), actual
        ),
    }
    write_result(result)

    actual_safe = []
    for label, (keep_sylvester, keep_newton) in VARIANTS.items():
        stage = safe_call(
            lambda label=label: SOLVERS[label](
                actual_repeated, seed_width=112
            ),
            actual_repeated,
        )
        full = safe_call(lambda label=label: parent(actual, label), actual)
        safe = bool(stage["passed"] and full["passed"])
        record = {
            "keep_sylvester": keep_sylvester,
            "keep_final_tensor_newton": keep_newton,
            "actual_stage": stage,
            "actual_parent": full,
            "actual_safe": safe,
            "rotations": [],
            "stage_timing": None,
            "parent_timing": None,
            "decision": "PENDING" if safe else "ELIMINATED_ACTUAL",
        }
        result["variants"][label] = record
        if safe:
            actual_safe.append(label)
        print(
            f"{label} actual_stage={stage['passed']} "
            f"actual_parent={full['passed']} safe={safe}",
            flush=True,
        )
        watchdog(f"actual_{label}")
        write_result(result)

    for label in actual_safe:
        record = result["variants"][label]
        rotation_safe = True
        for rotation in ROTATIONS:
            matrix, declared = matrix_for(rotation)
            mask, route_flags, fast_geometric = repeated_mask(matrix)
            repeated = matrix[mask].contiguous()
            stage = safe_call(
                lambda label=label: SOLVERS[label](repeated, seed_width=112),
                repeated,
            )
            full = safe_call(lambda label=label: parent(matrix, label), matrix)
            safe = bool((route_flags & 16) and stage["passed"] and full["passed"])
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "route_flags": route_flags,
                "fast_geometric": fast_geometric,
                "repeated_count": int(repeated.shape[0]),
                "repeated_indices": mask_indices(mask),
                "stage": stage,
                "parent": full,
                "safe": safe,
            }
            record["rotations"].append(row)
            rotation_safe &= safe
            print(
                f"{label} rotation={rotation} count={row['repeated_count']} "
                f"stage={stage['passed']} parent={full['passed']} safe={safe}",
                flush=True,
            )
            watchdog(f"{label}_rotation_{rotation}")
            write_result(result)
            del matrix, repeated
            if not safe:
                break
        if not rotation_safe:
            record["decision"] = "ELIMINATED_ROTATION"
            continue
        record["stage_timing"] = paired(
            lambda: ORIGINAL_SOLVER(actual_repeated, seed_width=112),
            lambda label=label: SOLVERS[label](
                actual_repeated, seed_width=112
            ),
            24,
        )
        record["parent_timing"] = paired(
            lambda: parent(actual, None),
            lambda label=label: parent(actual, label),
            24,
        )
        stage_timing = record["stage_timing"]
        parent_timing = record["parent_timing"]
        go = bool(
            stage_timing["median_paired_saving_ms"] >= 0.3
            and parent_timing["median_paired_saving_ms"] >= 0.5
        )
        record["decision"] = "GO" if go else "NO_GO_TIMING"
        print(
            f"{label} stage_save="
            f"{stage_timing['median_paired_saving_ms']:+.6f} "
            f"parent_save={parent_timing['median_paired_saving_ms']:+.6f} "
            f"decision={record['decision']}",
            flush=True,
        )
        watchdog(f"timing_{label}")
        write_result(result)

    promoted = [
        label for label, record in result["variants"].items()
        if record["decision"] == "GO"
    ]
    result["promoted_variants"] = promoted
    result["decision"] = "GO" if promoted else "NO_GO"
    result["production_solver_identity_preserved"] = bool(
        sub.mixed_repeated_krylov_eigh is ORIGINAL_SOLVER
        and sub._mixed_1024_repeated_partitioned is ORIGINAL_PARTITION
    )
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    print(json.dumps({
        "decision": result["decision"],
        "promoted_variants": promoted,
        "submission_sha256_at_finish": result["submission_sha256_at_finish"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
