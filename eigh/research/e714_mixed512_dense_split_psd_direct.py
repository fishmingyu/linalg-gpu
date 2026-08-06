"""Gate dense-split320 + PSD-direct320 on the mixed512 pooled n320 route.

Research only: production source stays hash locked.  The scheduler packs dense
rows before PSD rows, so this harness supplies the already-known dense count to
an owned-n320 leaf wrapper and keeps the PSD suffix on the production direct
solver.  It also captures the split finite-retry and PSD certificate masks.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
GPU1_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e714_mixed512_dense_split_psd_direct.json"
LOG = ROOT / "results/e714_mixed512_dense_split_psd_direct.log"
ORIGINAL_LEAF = sub.owned_eigh_n320
ORIGINAL_MIXED = sub.mixed_dense_fast
ORIGINAL_SPLIT_IMPL = sub._e083_split320_impl

_DENSE_COUNT: int | None = None
_SPLIT_SAFE_MASKS: list[torch.Tensor] = []


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != GPU1_UUID:
        raise RuntimeError(f"wrong physical GPU1: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU1 processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "logical_device": device,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def _record_split_safe(mask: torch.Tensor) -> None:
    _SPLIT_SAFE_MASKS.append(mask.detach().clone())


def build_capture_split_impl():
    source = inspect.getsource(ORIGINAL_SPLIT_IMPL)
    if source.count("_e083_split320_impl") != 2:
        raise RuntimeError("split320 recursive symbol count changed")
    source = source.replace("_e083_split320_impl", "_e714_split320_impl")
    old = """        failed = ~finite
        if bool(failed.any().item()):
"""
    new = """        failed = ~finite
        _e714_record_split_safe(failed)
        if bool(failed.any().item()):
"""
    if source.count(old) != 1:
        raise RuntimeError("split320 finite retry anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e714_record_split_safe"] = _record_split_safe
    exec(source, namespace)
    return namespace["_e714_split320_impl"]


CAPTURE_SPLIT_IMPL = build_capture_split_impl()


def finite_mask(vectors: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.isfinite(vectors).all(dim=(-2, -1)) & torch.isfinite(values).all(
        dim=-1
    )


@torch.no_grad()
def split_dense(matrix: torch.Tensor, *, capture: bool):
    if not capture:
        vectors, values = sub._e083_split320(matrix)
        exact = ~finite_mask(vectors, values)
        if bool(exact.any().item()):
            exact_values, exact_vectors = torch.linalg.eigh(
                matrix[exact].contiguous()
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[exact] = exact_vectors
            values[exact] = exact_values
        return vectors, values

    _SPLIT_SAFE_MASKS.clear()
    vectors, values = CAPTURE_SPLIT_IMPL(
        matrix, skip_first_checkpoint=True
    )
    if len(_SPLIT_SAFE_MASKS) != 1:
        raise RuntimeError(
            f"expected one top-level split retry mask, got {len(_SPLIT_SAFE_MASKS)}"
        )
    safe = _SPLIT_SAFE_MASKS[0]
    exact = ~finite_mask(vectors, values)
    if bool(exact.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            matrix[exact].contiguous()
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[exact] = exact_vectors
        values[exact] = exact_values
    split_dense.last_masks = (safe.detach().clone(), exact.detach().clone())
    return vectors, values


@torch.no_grad()
def hybrid_leaf(matrix: torch.Tensor, *, capture: bool = False):
    if _DENSE_COUNT is None:
        raise RuntimeError("dense count context is not set")
    dense_count = _DENSE_COUNT
    if not 0 <= dense_count <= matrix.shape[0]:
        raise RuntimeError(
            f"invalid dense count {dense_count} for projected {matrix.shape}"
        )
    if dense_count:
        dense_vectors, dense_values = split_dense(
            matrix[:dense_count].contiguous(), capture=capture
        )
    else:
        dense_vectors = matrix[:0]
        dense_values = matrix.new_empty((0, matrix.shape[-1]))
        if capture:
            empty = torch.zeros(0, device=matrix.device, dtype=torch.bool)
            split_dense.last_masks = (empty, empty)
    if dense_count < matrix.shape[0]:
        psd_vectors, psd_values = ORIGINAL_LEAF(
            matrix[dense_count:].contiguous()
        )
    else:
        psd_vectors = matrix[:0]
        psd_values = matrix.new_empty((0, matrix.shape[-1]))
    return (
        torch.cat((dense_vectors, psd_vectors), dim=0),
        torch.cat((dense_values, psd_values), dim=0),
    )


@contextlib.contextmanager
def leaf_mode(mode: str, dense_count: int):
    global _DENSE_COUNT
    previous_count = _DENSE_COUNT
    _DENSE_COUNT = dense_count
    if mode == "production":
        leaf = ORIGINAL_LEAF
    elif mode == "candidate":
        leaf = hybrid_leaf
    elif mode == "capture":
        leaf = lambda matrix: hybrid_leaf(matrix, capture=True)
    else:
        raise ValueError(mode)
    sub.owned_eigh_n320 = leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
        _DENSE_COUNT = previous_count


def matrix_for(rotation: int | None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@torch.no_grad()
def route_counts(matrix: torch.Tensor) -> dict[str, int]:
    masks = sub.mixed_profile_masks(matrix)
    return {name: int(mask.sum().item()) for name, mask in masks.items()}


@torch.no_grad()
def parent(matrix: torch.Tensor, mode: str, dense_count: int):
    with leaf_mode(mode, dense_count):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def captured_parent(matrix: torch.Tensor, mode: str, dense_count: int):
    captured_psd = []

    def mixed_wrapper(data: torch.Tensor, *, hybrid_solver=None):
        output = ORIGINAL_MIXED(data, hybrid_solver=hybrid_solver)
        psd_vectors = output[0][dense_count:]
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = psd_vectors.mT @ psd_vectors
        gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        risk = gram.abs().sum(dim=1).amax(dim=1) > 5.0e-3
        torch.set_float32_matmul_precision(previous)
        captured_psd.append(risk.detach().clone())
        return output

    sub.mixed_dense_fast = mixed_wrapper
    try:
        output = parent(matrix, mode, dense_count)
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = ORIGINAL_MIXED
    if len(captured_psd) != 1:
        raise RuntimeError(f"PSD mask capture count: {len(captured_psd)}")
    if mode == "capture":
        safe, exact = split_dense.last_masks
    else:
        safe = torch.zeros(dense_count, device=matrix.device, dtype=torch.bool)
        exact = torch.zeros_like(safe)
    return output, {
        "split_safe_retry": safe,
        "split_exact_fallback": exact,
        "psd_certificate_fallback": captured_psd[0],
    }


@torch.no_grad()
def capture_projected(matrix: torch.Tensor, dense_count: int):
    captured = []

    def wrapper(projected: torch.Tensor):
        captured.append(projected.detach().clone())
        return ORIGINAL_LEAF(projected)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    if len(captured) != 1:
        raise RuntimeError(f"projected capture count: {len(captured)}")
    expected = dense_count + route_counts(matrix)["psd"]
    if captured[0].shape[0] != expected:
        raise RuntimeError(
            f"pooled rows {captured[0].shape[0]} != dense+PSD {expected}"
        )
    return output, captured[0]


def checked(matrix: torch.Tensor, output) -> dict:
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": checker, "finite": finite, "passed": bool(checker[0] and finite)}


def mask_indices(mask: torch.Tensor) -> list[int]:
    return [int(x) for x in torch.nonzero(mask)[:, 0].cpu().tolist()]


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


@torch.no_grad()
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    lines = []
    before = environment("start")
    actual, _ = matrix_for(None)
    actual_counts = route_counts(actual)
    dense_count = actual_counts["dense"]
    production_output, projected = capture_projected(actual, dense_count)
    production_actual = checked(actual, production_output)
    del production_output

    checks = []
    strict = production_actual["passed"]
    masks_equal = True
    for rotation in (None, *ROTATIONS):
        matrix, declared = (
            (actual, DECLARED_SEED) if rotation is None else matrix_for(rotation)
        )
        counts = route_counts(matrix)
        local_dense = counts["dense"]
        production, production_masks = captured_parent(
            matrix, "production", local_dense
        )
        candidate, candidate_masks = captured_parent(
            matrix, "capture", local_dense
        )
        production_check = checked(matrix, production)
        candidate_check = checked(matrix, candidate)
        psd_equal = bool(
            torch.equal(
                production_masks["psd_certificate_fallback"],
                candidate_masks["psd_certificate_fallback"],
            )
        )
        local_masks_equal = psd_equal
        masks_equal &= local_masks_equal
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "route_counts": counts,
            "production": production_check,
            "candidate": candidate_check,
            "masks": {
                "production_psd_fallback_indices": mask_indices(
                    production_masks["psd_certificate_fallback"]
                ),
                "candidate_psd_fallback_indices": mask_indices(
                    candidate_masks["psd_certificate_fallback"]
                ),
                "psd_fallback_mask_equal": psd_equal,
                "candidate_dense_split_safe_retry_indices": mask_indices(
                    candidate_masks["split_safe_retry"]
                ),
                "candidate_dense_split_exact_fallback_indices": mask_indices(
                    candidate_masks["split_exact_fallback"]
                ),
            },
        }
        row["passed"] = bool(
            production_check["passed"]
            and candidate_check["passed"]
            and local_masks_equal
        )
        strict &= row["passed"]
        checks.append(row)
        line = (
            f"rotation={rotation} passed={row['passed']} dense={local_dense} "
            f"psd={counts['psd']} psd_mask_equal={psd_equal} "
            f"split_safe={row['masks']['candidate_dense_split_safe_retry_indices']} "
            f"split_exact={row['masks']['candidate_dense_split_exact_fallback_indices']}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"check_{rotation}")
        del production, candidate
        if rotation is not None:
            del matrix

    stage_timing = None
    parent_timing = None
    if strict:
        environment("before_stage")
        global _DENSE_COUNT
        _DENSE_COUNT = dense_count
        stage_timing = paired(
            lambda: ORIGINAL_LEAF(projected),
            lambda: hybrid_leaf(projected),
            24,
            "n320_stage",
            lines,
        )
        _DENSE_COUNT = None
        environment("before_parent")
        parent_timing = paired(
            lambda: parent(actual, "production", dense_count),
            lambda: parent(actual, "candidate", dense_count),
            32,
            "parent",
            lines,
        )

    gate = bool(
        strict
        and parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= 0.5
        and parent_timing["candidate_faster_pairs"] >= 20
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_CORRECTNESS" if not strict else "NO_GO_PARENT"
    )
    after = environment("finish")
    result = {
        "experiment": "E714 mixed512 dense split320 + PSD direct320 hybrid",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "actual_route_counts": actual_counts,
        "actual_projected_shape": list(projected.shape),
        "production_actual": production_actual,
        "checks": checks,
        "strict_actual_and_four_rotations": strict,
        "all_psd_fallback_masks_equal": masks_equal,
        "stage24": stage_timing,
        "parent32": parent_timing,
        "gate": {
            "required_parent_paired_saving_ms": 0.5,
            "required_parent_wins": 20,
            "required_parent_pairs": 32,
            "passed": gate,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} strict={strict} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": decision,
                "strict": strict,
                "stage24": stage_timing,
                "parent32": parent_timing,
                "gate": gate,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
