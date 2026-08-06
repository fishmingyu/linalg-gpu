"""BW428: CQR phase ledger and packed-factor Blackwell prototype.

The production n512 CQR POTRF already stores its working factor in packed
shared memory, but expands it to a dense 256x256 tensor before all factor and
RHS triangular solves.  This research-only candidate keeps both diagonal
factors packed end-to-end and teaches the existing SIMT/WMMA TRSM kernels to
address packed lower triangles.  Gram formation and ridge mathematics are
unchanged; ridge remains fused into the POTRF load/diagonal path.

The script first decomposes production CQR calls into Gram, ridge/allocation,
POTRF, factor-TRSM, Schur/RHS updates, and RHS-TRSM phases on dense1024,
dense2048, and nearrank1024.  The packed candidate must clear 3% on the
dense1024 parent before it is tested on the other two parents.  No source in
``submission.py`` is edited.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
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
TRI = 256 * 257 // 2
CASES = (
    ("dense1024", 60, 1024, 2, 75342, "dense"),
    ("dense2048", 8, 2048, 1, 224466, "dense"),
    ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
)

_PHASE_RECORDS: list[dict[str, Any]] | None = None


@contextlib.contextmanager
def phase(name: str, family: str, shape, pass_index: int) -> Iterator[None]:
    if _PHASE_RECORDS is None:
        yield
        return
    record = {
        "name": name,
        "family": family,
        "shape": list(shape),
        "pass": pass_index,
        "start": torch.cuda.Event(enable_timing=True),
        "end": torch.cuda.Event(enable_timing=True),
    }
    _PHASE_RECORDS.append(record)
    record["start"].record()
    try:
        yield
    finally:
        record["end"].record()


def finalize_phases(records: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, dict[str, Any]] = {}
    for record in records:
        record["ms"] = record["start"].elapsed_time(record["end"])
        del record["start"], record["end"]
        key = f"{record['family']}.{record['name']}"
        row = aggregate.setdefault(key, {"calls": 0, "total_ms": 0.0, "shapes": []})
        row["calls"] += 1
        row["total_ms"] += record["ms"]
        if record["shape"] not in row["shapes"]:
            row["shapes"].append(record["shape"])
    return {"calls": records, "aggregate": aggregate}


@torch.no_grad()
def profiled_factor512(gram: torch.Tensor, ridge: float, pass_index: int):
    family = "e084_n512"
    shape = gram.shape
    with phase("scale", family, shape, pass_index):
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    with phase("potrf0", family, shape, pass_index):
        l00 = sub._e084_potrf256_strided(
            gram,
            scale,
            leading_dimension=512,
            row_offset=0,
            column_offset=0,
            ridge=ridge,
        )
    with phase("factor_trsm", family, shape, pass_index):
        l10 = sub._e084_trsm256_simt_strided(
            gram,
            l00,
            source_rows=512,
            source_columns=512,
            row_offset=256,
            column_offset=0,
            rows=256,
        )
    with phase("schur_update", family, shape, pass_index):
        schur = torch.baddbmm(
            gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0
        )
    with phase("potrf1", family, shape, pass_index):
        l11 = sub._e084_potrf256_strided(
            schur,
            scale,
            leading_dimension=256,
            row_offset=0,
            column_offset=0,
            ridge=ridge,
        )
    return l00, l10, l11


@torch.no_grad()
def profiled_solve512(matrix: torch.Tensor, factors, pass_index: int):
    family = "e084_n512"
    shape = matrix.shape
    l00, l10, l11 = factors
    rows = matrix.shape[1]
    with phase("output_alloc", family, shape, pass_index):
        output = torch.empty(
            (matrix.shape[0], rows, 512), device=matrix.device, dtype=matrix.dtype
        )
    with phase("rhs_trsm0", family, shape, pass_index):
        y0 = sub._e084_trsm256_tensor_strided(
            matrix,
            l00,
            source_rows=rows,
            source_columns=512,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=0,
        )
    with phase("rhs_update", family, shape, pass_index):
        residual = torch.baddbmm(
            matrix[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
        )
    with phase("rhs_trsm1", family, shape, pass_index):
        sub._e084_trsm256_tensor_strided(
            residual,
            l11,
            source_rows=rows,
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=256,
        )
    return output


@torch.no_grad()
def profiled_e084_cqr(matrix: torch.Tensor, **kwargs):
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    gram_precision = kwargs.get("gram_precision", "highest")
    result = matrix
    for pass_index in range(passes):
        with phase("gram", "e084_n512", result.shape, pass_index):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(gram_precision)
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        factors = profiled_factor512(gram, pass_ridge, pass_index)
        result = profiled_solve512(result, factors, pass_index)
    return result


@torch.no_grad()
def profiled_generic_cqr(matrix: torch.Tensor, **kwargs):
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    inverse_precision = kwargs.get("inverse_precision", "highest")
    gram_precision = kwargs.get("gram_precision", "highest")
    result = matrix
    batch, _, rank = result.shape
    with phase("eye_alloc", "generic", result.shape, -1):
        eye = torch.eye(rank, device=result.device).expand(batch, -1, -1)
    for pass_index in range(passes):
        with phase("gram", "generic", result.shape, pass_index):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(gram_precision)
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
        with phase("ridge_alloc", "generic", result.shape, pass_index):
            scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
            shifted = gram + pass_ridge * scale[:, None, None] * eye
        with phase("potrf", "generic", result.shape, pass_index):
            lower = torch.linalg.cholesky(shifted)
        with phase("rhs_trsm", "generic", result.shape, pass_index):
            result = sub.block_inverse_triangular_solve(
                result, lower, precision=inverse_precision
            )
    return result


def packed_potrf_source() -> str:
    name = "bw428_potrf256_packed_tf32x3_w16"
    source = sub._E084_POTRF256_SOURCE.replace(
        "potrf256_strided_tf32x3_w16", name
    )
    old = '''  float* destination = lower + (long long)matrix_id * NN;
  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
}'''
    new = '''  float* destination = lower + (long long)matrix_id * TRI;
  for (int index = tid; index < TRI; index += blockDim.x)
    destination[index] = factor[index];
}'''
    if source.count(old) != 1:
        raise RuntimeError("POTRF dense-output template changed")
    return source.replace(old, new, 1)


def packed_simt_source() -> str:
    name = "bw428_right_trsm256_packed_simt"
    source = sub._E084_SIMT_TRSM256_SOURCE.replace(
        "right_trsm256_strided_panel32_rows32", name
    )
    source = source.replace(
        "    constexpr int NN = N * N;",
        "    constexpr int TRI = N * (N + 1) / 2;",
    )
    source = source.replace(
        "    const float* factor = lower + (long long)matrix_id * NN;",
        "    const float* factor = lower + (long long)matrix_id * TRI;",
    )
    source = source.replace(
        "factor[column * N + k]", "factor[column * (column + 1) / 2 + k]"
    ).replace(
        "factor[column * N + column]",
        "factor[column * (column + 1) / 2 + column]",
    )
    return source


def packed_tensor_source() -> str:
    name = "bw428_right_trsm256_packed_wmma"
    source = sub._E084_TENSOR_TRSM256_SOURCE.replace(
        "right_trsm256_wmma_tf32x1_w4", name
    )
    source = source.replace(
        "constexpr int NN = N * N;", "constexpr int TRI = N * (N + 1) / 2;"
    )
    source = source.replace(
        "const float* factor = lower + (long long)matrix_id * NN;",
        "const float* factor = lower + (long long)matrix_id * TRI;",
    )
    source = source.replace(
        "factor[column * N + k]", "factor[column * (column + 1) / 2 + k]"
    ).replace(
        "factor[column * N + column]",
        "factor[column * (column + 1) / 2 + column]",
    ).replace(
        "factor[(output_column + i) * N + panel + j]",
        "factor[(output_column + i) * (output_column + i + 1) / 2 + panel + j]",
    )
    return source


@functools.cache
def packed_kernels():
    specs = (
        (packed_potrf_source(), "bw428_potrf256_packed_tf32x3_w16"),
        (packed_simt_source(), "bw428_right_trsm256_packed_simt"),
        (packed_tensor_source(), "bw428_right_trsm256_packed_wmma"),
    )
    return tuple(
        sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)
        for source, name in specs
    )


@torch.no_grad()
def packed_potrf(
    matrix: torch.Tensor,
    scale: torch.Tensor,
    *,
    leading_dimension: int,
    row_offset: int,
    column_offset: int,
    ridge: float,
):
    output = torch.empty((matrix.shape[0], TRI), device=matrix.device)
    packed_kernels()[0].launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (
            matrix,
            scale,
            output,
            matrix.shape[0],
            leading_dimension,
            row_offset,
            column_offset,
            float(ridge),
        ),
        shared_mem=sub._E084_POTRF256_SHARED,
    )
    return output


@torch.no_grad()
def packed_simt_trsm(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    source_rows: int,
    source_columns: int,
    row_offset: int,
    column_offset: int,
    rows: int,
):
    output = torch.empty((matrix.shape[0], rows, 256), device=matrix.device)
    packed_kernels()[1].launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (256, 1, 1),
        (
            matrix,
            lower,
            output,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
        ),
        shared_mem=sub._E084_SIMT_TRSM256_SHARED,
    )
    return output


@torch.no_grad()
def packed_tensor_trsm(
    matrix: torch.Tensor,
    lower: torch.Tensor,
    *,
    source_rows: int,
    source_columns: int,
    row_offset: int,
    column_offset: int,
    rows: int,
    destination: torch.Tensor,
    destination_column_offset: int,
):
    packed_kernels()[2].launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            lower,
            destination,
            matrix.shape[0],
            source_rows,
            source_columns,
            row_offset,
            column_offset,
            rows,
            destination.shape[-1],
            destination_column_offset,
        ),
        shared_mem=sub._E084_TENSOR_TRSM256_SHARED,
    )
    return destination[:, :, destination_column_offset : destination_column_offset + 256]


@torch.no_grad()
def packed_factor512(gram: torch.Tensor, ridge: float, pass_index: int):
    shape = gram.shape
    with phase("scale", "e084_packed", shape, pass_index):
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    with phase("potrf0", "e084_packed", shape, pass_index):
        l00 = packed_potrf(
            gram, scale, leading_dimension=512, row_offset=0, column_offset=0, ridge=ridge
        )
    with phase("factor_trsm", "e084_packed", shape, pass_index):
        l10 = packed_simt_trsm(
            gram,
            l00,
            source_rows=512,
            source_columns=512,
            row_offset=256,
            column_offset=0,
            rows=256,
        )
    with phase("schur_update", "e084_packed", shape, pass_index):
        schur = torch.baddbmm(
            gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0
        )
    with phase("potrf1", "e084_packed", shape, pass_index):
        l11 = packed_potrf(
            schur, scale, leading_dimension=256, row_offset=0, column_offset=0, ridge=ridge
        )
    return l00, l10, l11


@torch.no_grad()
def packed_solve512(matrix: torch.Tensor, factors, pass_index: int):
    l00, l10, l11 = factors
    shape = matrix.shape
    rows = matrix.shape[1]
    with phase("output_alloc", "e084_packed", shape, pass_index):
        output = torch.empty((matrix.shape[0], rows, 512), device=matrix.device)
    with phase("rhs_trsm0", "e084_packed", shape, pass_index):
        y0 = packed_tensor_trsm(
            matrix,
            l00,
            source_rows=rows,
            source_columns=512,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=0,
        )
    with phase("rhs_update", "e084_packed", shape, pass_index):
        residual = torch.baddbmm(
            matrix[:, :, 256:], y0, l10.mT, beta=1.0, alpha=-1.0
        )
    with phase("rhs_trsm1", "e084_packed", shape, pass_index):
        packed_tensor_trsm(
            residual,
            l11,
            source_rows=rows,
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=rows,
            destination=output,
            destination_column_offset=256,
        )
    return output


@torch.no_grad()
def packed_e084_cqr(matrix: torch.Tensor, **kwargs):
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    gram_precision = kwargs.get("gram_precision", "highest")
    result = matrix
    for pass_index in range(passes):
        with phase("gram", "e084_packed", result.shape, pass_index):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(gram_precision)
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = packed_solve512(
            result, packed_factor512(gram, pass_ridge, pass_index), pass_index
        )
    return result


@contextlib.contextmanager
def bindings(mode: str) -> Iterator[None]:
    original_e084 = sub._e084_cholesky_orthonormalize512
    original_generic = sub.cholesky_orthonormalize
    if mode == "profile_production":
        sub._e084_cholesky_orthonormalize512 = profiled_e084_cqr
        sub.cholesky_orthonormalize = profiled_generic_cqr
    elif mode == "packed":
        sub._e084_cholesky_orthonormalize512 = packed_e084_cqr
    elif mode != "production":
        raise ValueError(mode)
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = original_e084
        sub.cholesky_orthonormalize = original_generic


@torch.no_grad()
def phase_profile(matrix: torch.Tensor, mode: str) -> dict[str, Any]:
    global _PHASE_RECORDS
    records: list[dict[str, Any]] = []
    _PHASE_RECORDS = records
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        with bindings(mode):
            start.record()
            output = sub.custom_kernel(matrix)
            end.record()
        end.synchronize()
    finally:
        _PHASE_RECORDS = None
    checker = check_implementation(matrix, output)
    del output
    return {
        "mode": mode,
        "parent_ms": start.elapsed_time(end),
        "checker": {"passed": bool(checker[0]), "message": checker[1]},
        "phases": finalize_phases(records),
    }


def elapsed(matrix: torch.Tensor, packed: bool):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    with bindings("packed" if packed else "production"):
        output = sub.custom_kernel(matrix)
    end.record()
    end.synchronize()
    duration = start.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired_parent(matrix: torch.Tensor, pairs: int) -> dict[str, Any]:
    for _ in range(2):
        with bindings("production"):
            sub.custom_kernel(matrix)
        with bindings("packed"):
            sub.custom_kernel(matrix)
    torch.cuda.synchronize()
    samples = {"production": [], "packed": []}
    deltas = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for packed in order:
            name = "packed" if packed else "production"
            sample = elapsed(matrix, packed)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["packed"] - local["production"])
    baseline = statistics.median(samples["production"])
    candidate = statistics.median(samples["packed"])
    return {
        "production_median_ms": baseline,
        "packed_median_ms": candidate,
        "speedup": baseline / candidate,
        "reduction_percent": 100.0 * (1.0 - candidate / baseline),
        "median_paired_delta_ms": statistics.median(deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


def matrix_for(spec):
    _, batch, n, cond, declared_seed, case = spec
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


def markdown(result: dict[str, Any]) -> str:
    lines = [
        "# BW428 CQR phase ledger",
        "",
        "CUDA-event timings on real parent inputs. Production phase profiles "
        "include event overhead and are intended for attribution; promotion "
        "uses uninstrumented cold paired timings.",
        "",
        "## Production phases",
        "",
        "| Parent | Phase | Calls | Total ms |",
        "|---|---|---:|---:|",
    ]
    for label, row in result["baseline_profiles"].items():
        for phase_name, phase_row in sorted(row["phases"]["aggregate"].items()):
            lines.append(
                f"| {label} | {phase_name} | {phase_row['calls']} | "
                f"{phase_row['total_ms']:.4f} |"
            )
    lines.extend(
        [
            "",
            "## Candidate gate",
            "",
            "| Parent | Production | Packed | Reduction | Checker | Gate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for label, row in result["candidate_tests"].items():
        timing = row["timing"]
        lines.append(
            f"| {label} | {timing['production_median_ms']:.4f} | "
            f"{timing['packed_median_ms']:.4f} | "
            f"{timing['reduction_percent']:.2f}% | "
            f"{'PASS' if row['profile']['checker']['passed'] else 'FAIL'} | "
            f"{'PASS' if row['gate'] else 'FAIL'} |"
        )
    lines.extend(["", f"Decision: {result['decision']}", ""])
    return "\n".join(lines)


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("BW428 requires the default CUDA stream")
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current_stream, "default": default_stream},
        "candidate": {
            "name": "packed_n256_potrf_factor_and_trsm",
            "factor_elements_before": 2 * 256 * 256,
            "factor_elements_after": 2 * TRI,
            "ridge_still_fused_in_potrf": True,
            "gram_math_unchanged": True,
            "submission_modified": False,
        },
        "baseline_profiles": {},
        "candidate_tests": {},
        "dense1024_gate_required": 1.03,
    }

    # Profile both n512-owned and generic CQR on all three real parents first.
    for spec in CASES:
        label = spec[0]
        matrix = matrix_for(spec)
        with bindings("production"):
            sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        result["baseline_profiles"][label] = phase_profile(
            matrix, "profile_production"
        )
        print(
            "profile",
            label,
            result["baseline_profiles"][label]["phases"]["aggregate"],
            flush=True,
        )
        del matrix

    # Compile before candidate timing and enforce the dense1024 parent gate.
    packed_kernels()
    dense_spec = CASES[0]
    dense = matrix_for(dense_spec)
    candidate_profile = phase_profile(dense, "packed")
    timing = paired_parent(dense, pairs)
    gate = bool(candidate_profile["checker"]["passed"] and timing["speedup"] >= 1.03)
    result["candidate_tests"]["dense1024"] = {
        "profile": candidate_profile,
        "timing": timing,
        "gate": gate,
    }
    print("candidate dense1024", timing, "gate", gate, flush=True)
    del dense

    if gate:
        for spec in CASES[1:]:
            label = spec[0]
            matrix = matrix_for(spec)
            profile = phase_profile(matrix, "packed")
            local_timing = paired_parent(matrix, pairs)
            local_gate = bool(
                profile["checker"]["passed"] and local_timing["speedup"] >= 1.03
            )
            result["candidate_tests"][label] = {
                "profile": profile,
                "timing": local_timing,
                "gate": local_gate,
            }
            print("candidate", label, local_timing, "gate", local_gate, flush=True)
            del matrix
        result["decision"] = (
            "promote" if all(row["gate"] for row in result["candidate_tests"].values())
            else "close: packed CQR did not clear all three parent gates"
        )
    else:
        result["decision"] = (
            "close at dense1024 gate; other candidate parents intentionally skipped"
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw428_cqr_packed_factor.json",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=ROOT / "research" / "bw428_cqr_phase_ledger.md",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW428 requires at least seven cold pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    args.ledger.write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"decision": result["decision"]}, indent=2), flush=True)
    print(f"wrote {args.output} and {args.ledger}", flush=True)


if __name__ == "__main__":
    main()
