"""Fuse E470 CQR352 block packing and final factor assembly.

POTRF176, TRSM176, Schur baddbmm, and torch triangular solve are unchanged.
The candidate replaces three ``contiguous`` indexing copies with one packed
copy and replaces a fresh 352x352 allocation plus three slice assignments
with one assembly into the now-dead Gram storage.
"""

from __future__ import annotations

import contextlib
import json
import statistics
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub._e470_geometric_cqr352


@triton.jit
def _pack_gram_blocks(gram, packed, elements: tl.constexpr, BLOCK: tl.constexpr):
    batch = tl.program_id(0)
    block_id = tl.program_id(1)
    linear = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < elements
    row = linear // 176
    column = linear - row * 176
    source_row = row + tl.where(block_id == 0, 0, 176)
    source_column = column + tl.where(block_id == 2, 176, 0)
    value = tl.load(
        gram + batch * 352 * 352 + source_row * 352 + source_column,
        mask=mask,
        other=0.0,
    )
    # Layout [block_id, batch, 176, 176] makes each block batch contiguous.
    tl.store(
        packed + (block_id * tl.num_programs(0) + batch) * elements + linear,
        value,
        mask=mask,
    )


@triton.jit
def _assemble_lower_blocks(
    lower00, lower10, lower11, lower, elements: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    block_id = tl.program_id(1)
    linear = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = linear < elements
    row = linear // 176
    column = linear - row * 176
    source = tl.where(
        block_id == 0,
        tl.load(lower00 + batch * elements + linear, mask=mask, other=0.0),
        tl.where(
            block_id == 1,
            tl.load(lower10 + batch * elements + linear, mask=mask, other=0.0),
            tl.load(lower11 + batch * elements + linear, mask=mask, other=0.0),
        ),
    )
    output_row = row + tl.where(block_id == 0, 0, 176)
    output_column = column + tl.where(block_id == 2, 176, 0)
    tl.store(
        lower + batch * 352 * 352 + output_row * 352 + output_column,
        source,
        mask=mask,
    )


@torch.no_grad()
def candidate_cqr(matrix: torch.Tensor) -> torch.Tensor:
    batch, _, rank = matrix.shape
    if rank != 352:
        raise ValueError("geometric CQR requires rank 352")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = matrix.mT @ matrix
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        diagonal_scale = diagonal.mean(dim=-1)
        diagonal.add_(3.0e-6 * diagonal_scale[:, None])

        elements = 176 * 176
        packed = torch.empty(
            (3, batch, 176, 176), device=matrix.device, dtype=matrix.dtype
        )
        _pack_gram_blocks[(batch, 3, triton.cdiv(elements, 4096))](
            gram,
            packed,
            elements=elements,
            BLOCK=4096,
            num_warps=8,
            num_stages=1,
        )
        gram00, gram10, gram11 = packed[0], packed[1], packed[2]
        lower00 = torch.empty_like(gram00)
        sub._e202_n352_potrf176_kernel().launch(
            (batch, 1, 1),
            (640, 1, 1),
            (gram00, lower00, batch, 0.0),
            shared_mem=(176 * 176 + 1) * 4,
        )
        lower10 = torch.empty_like(gram10)
        sub._n176_choleskyqr_kernel(
            "right_trsm176_block16_rows16"
        ).launch(
            (batch, 11, 1),
            (256, 1, 1),
            (gram10, lower00, lower10, batch, 176),
            shared_mem=176 * 16 * 4,
        )
        schur = torch.baddbmm(
            gram11, lower10, lower10.mT, beta=1.0, alpha=-1.0
        )
        lower11 = torch.empty_like(schur)
        sub._e202_n352_potrf176_kernel().launch(
            (batch, 1, 1),
            (640, 1, 1),
            (schur, lower11, batch, 0.0),
            shared_mem=(176 * 176 + 1) * 4,
        )

        # Gram is dead after the Schur factor.  Reuse its storage for the full
        # triangular factor; the untouched top-right quadrant is ignored by
        # upper=False exactly as in production's empty_like allocation.
        _assemble_lower_blocks[(batch, 3, triton.cdiv(elements, 4096))](
            lower00,
            lower10,
            lower11,
            gram,
            elements=elements,
            BLOCK=4096,
            num_warps=8,
            num_stages=1,
        )
        return torch.linalg.solve_triangular(
            gram, matrix.mT, upper=False
        ).mT
    finally:
        torch.set_float32_matmul_precision(previous)


def event():
    return torch.cuda.Event(enable_timing=True)


@torch.no_grad()
def baseline_stage_profile(matrix: torch.Tensor):
    marks = [event() for _ in range(10)]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        marks[0].record()
        gram = matrix.mT @ matrix
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        diagonal_scale = diagonal.mean(dim=-1)
        diagonal.add_(3.0e-6 * diagonal_scale[:, None])
        marks[1].record()
        gram00 = gram[:, :176, :176].contiguous()
        marks[2].record()
        lower00 = torch.empty_like(gram00)
        sub._e202_n352_potrf176_kernel().launch(
            (matrix.shape[0], 1, 1), (640, 1, 1),
            (gram00, lower00, matrix.shape[0], 0.0),
            shared_mem=(176 * 176 + 1) * 4,
        )
        marks[3].record()
        gram10 = gram[:, 176:, :176].contiguous()
        marks[4].record()
        lower10 = torch.empty_like(gram10)
        sub._n176_choleskyqr_kernel("right_trsm176_block16_rows16").launch(
            (matrix.shape[0], 11, 1), (256, 1, 1),
            (gram10, lower00, lower10, matrix.shape[0], 176),
            shared_mem=176 * 16 * 4,
        )
        marks[5].record()
        schur = torch.baddbmm(
            gram[:, 176:, 176:].contiguous(), lower10, lower10.mT,
            beta=1.0, alpha=-1.0,
        )
        marks[6].record()
        lower11 = torch.empty_like(schur)
        sub._e202_n352_potrf176_kernel().launch(
            (matrix.shape[0], 1, 1), (640, 1, 1),
            (schur, lower11, matrix.shape[0], 0.0),
            shared_mem=(176 * 176 + 1) * 4,
        )
        marks[7].record()
        lower = torch.empty_like(gram)
        lower[:, :176, :176] = lower00
        lower[:, 176:, :176] = lower10
        lower[:, 176:, 176:] = lower11
        marks[8].record()
        result = torch.linalg.solve_triangular(
            lower, matrix.mT, upper=False
        ).mT
        marks[9].record(); marks[9].synchronize()
        labels = (
            "gram_ridge", "pack00", "potrf00", "pack10", "trsm10",
            "pack11_schur", "potrf11", "assemble_lower", "tall_solve",
        )
        values = {
            label: marks[index].elapsed_time(marks[index + 1])
            for index, label in enumerate(labels)
        }
        values["total"] = marks[0].elapsed_time(marks[-1])
        return result, values
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function):
    clear_l2_cache()
    begin = event(); end = event()
    begin.record(); output = function(); end.record(); end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(a, b, pairs: int):
    for _ in range(4):
        a(); b()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", a), ("candidate", b))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "speedup": production / candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "paired_delta_median_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


def data_for(seed: int):
    return generate_input(
        60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
    )


@torch.no_grad()
def checkpoint_input(data: torch.Tensor):
    eye = torch.eye(1024, device=data.device).expand(60, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return data @ (data @ eye[:, :, :352].clone())
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched():
    sub._e470_geometric_cqr352 = candidate_cqr
    try:
        yield
    finally:
        sub._e470_geometric_cqr352 = ORIGINAL_CQR


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def checks(data: torch.Tensor):
    with patched():
        parent_output = sub.custom_kernel(data)
        direct_output = sub._lowrank_geometric352_eigh(data)
    return {
        "parent": check_implementation(data, parent_output),
        "direct_before_certificate": check_implementation(data, direct_output),
    }


@torch.no_grad()
def main() -> None:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    checkpoint = checkpoint_input(actual)

    for _ in range(3):
        baseline_stage_profile(checkpoint)
    stage_samples = []
    for _ in range(11):
        _, row = baseline_stage_profile(checkpoint)
        stage_samples.append(row)
    stage_medians = {
        key: statistics.median(row[key] for row in stage_samples)
        for key in stage_samples[0]
    }
    production = ORIGINAL_CQR(checkpoint)
    candidate = candidate_cqr(checkpoint)
    torch.cuda.synchronize()
    numerical = {
        "max_abs_difference": float((candidate - production).abs().amax()),
        "mean_abs_difference": float((candidate - production).abs().mean()),
        "finite": bool(torch.isfinite(candidate).all()),
    }
    isolated = paired(
        lambda: ORIGINAL_CQR(checkpoint),
        lambda: candidate_cqr(checkpoint),
        40,
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "fused 3-block Gram pack + reuse Gram for fused lower assembly",
        "stage_profile": {
            "medians_ms": stage_medians,
            "samples_ms": stage_samples,
        },
        "numerical": numerical,
        "isolated_cqr": isolated,
        "parent_gate": "stable isolated improvement >= 0.5%",
        "submission_modified": False,
    }
    print("stages", stage_medians, flush=True)
    print("numerical", numerical, flush=True)
    print("isolated", isolated, flush=True)
    if not numerical["finite"] or isolated["improvement_fraction"] < 0.005:
        result["decision"] = "kill: isolated CQR gate failed"
    else:
        result["actual_checker"] = checks(actual)
        result["parent_timing"] = paired(
            lambda: parent(actual, False), lambda: parent(actual, True), 36
        )
        result["rotations"] = []
        for global_seed in ROTATIONS:
            seed = _combine(DECLARED_SEED, global_seed)
            row = {
                "global_seed": global_seed,
                "combined_seed": seed,
                **checks(data_for(seed)),
            }
            result["rotations"].append(row)
            print("rotation", global_seed, row, flush=True)
        result["known_fuzz"] = {
            "raw_seed": 99173,
            **checks(data_for(99173)),
        }
        all_checks = (
            result["actual_checker"]["parent"][0]
            and result["actual_checker"]["direct_before_certificate"][0]
            and all(
                row["parent"][0] and row["direct_before_certificate"][0]
                for row in result["rotations"]
            )
            and result["known_fuzz"]["parent"][0]
            and result["known_fuzz"]["direct_before_certificate"][0]
        )
        result["decision"] = (
            "promote for integration audit" if all_checks
            else "kill: validation failure"
        )
        print("parent", result["parent_timing"], flush=True)
        print("raw99173", result["known_fuzz"], flush=True)
    path = ROOT / "results" / "bw444_e470_cqr352_fused_assembly.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
