"""E839: fixed-rank resident POTRF+TRSM for mixed512 lowrank CQR.

The candidate changes ownership rather than translating a kernel mechanically:
one CTA factors each Gram matrix in packed shared memory and immediately solves
all RHS rows while the factor is resident.  It deletes the global ``lower``
materialization and the POTRF -> TRSM launch dependency for ranks 96/128/192.

The source is loaded directly from the frozen E836 tar archive; workspace
``submission.py`` is never imported or modified.
"""

from __future__ import annotations

from collections import defaultdict
import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import tempfile
import importlib.util

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARCHIVE = ROOT / "archive/e836_candidate_0fa22f38/freeze.tar.gz"
EXPECTED_HASH = "0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98"
GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e839_mixed512_resident_cqr_solver.json"
LOG = ROOT / "results/e839_mixed512_resident_cqr_solver.log"
STAGE_PAIRS = 20
PARENT_PAIRS = 20
PARENT_GATE_MS = 2.0
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_SOURCE_TEMP = tempfile.TemporaryDirectory(prefix="e839_0fa22f38_")


def load_submission():
    with tarfile.open(ARCHIVE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from E836 archive")
        source = member.read()
    observed = sha256_bytes(source)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"archive source drift: {observed}")
    # Triton JIT decorators call inspect.getsourcelines while the module is
    # imported, so the verified tar member must have a real temporary path.
    source_path = Path(_SOURCE_TEMP.name) / "submission.py"
    source_path.write_bytes(source)
    spec = importlib.util.spec_from_file_location(
        "e839_submission", source_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not create isolated submission spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_submission()

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_CQR96 = sub._rankdef_cqr96
ORIGINAL_CQR128 = sub._rankdef_cqr128
ORIGINAL_CQR192 = sub._rankdef_cqr192
ORIGINAL_COMPLEMENT = sub._rankdef_householder_complement
_KERNELS = {}
_CALLS = []


def environment(stage: str) -> dict:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"expected physical GPU1, got {uuid}")
    if current != default:
        raise RuntimeError("default CUDA stream required")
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
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU1 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "shared_memory_per_block_optin": props.shared_memory_per_block_optin,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_submission_sha256": EXPECTED_HASH,
        "active_submission_sha256_ignored": file_hash(ROOT / "submission.py"),
    }


def resident_source(n: int, threads: int) -> tuple[str, str]:
    name = f"e839_resident_potrf_trsm_n{n}_t{threads}"
    source = r'''
#include <cuda_runtime.h>

constexpr int N = @N@;
constexpr int NN = N * N;
constexpr int TRI = N * (N + 1) / 2;
constexpr int PANEL = 16;

__device__ __forceinline__ int pidx(int row, int column) {
  return row * (row + 1) / 2 + column;
}

extern "C" __global__ __launch_bounds__(@THREADS@, 1)
void @NAME@(
    const float* __restrict__ matrix,
    const float* __restrict__ gram,
    float* __restrict__ output,
    int batch,
    int rows,
    float ridge) {
  const int matrix_id = blockIdx.x;
  const int tid = threadIdx.x;
  if (matrix_id >= batch) return;

  extern __shared__ float storage[];
  float* factor = storage;
  float* diagonal_mean = factor + TRI;
  const float* gram_b = gram + (long long)matrix_id * NN;

  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    if (row >= column) factor[pidx(row, column)] = gram_b[index];
  }
  if (tid == 0) {
    float total = 0.0f;
    #pragma unroll
    for (int axis = 0; axis < N; ++axis)
      total += gram_b[axis * N + axis];
    *diagonal_mean = total * (1.0f / N);
  }
  __syncthreads();
  const float shift = ridge * (*diagonal_mean);

  // This is production's packed block16 Cholesky association.  The factor
  // intentionally remains in shared memory after the final panel.
  #pragma unroll 1
  for (int panel = 0; panel < N; panel += PANEL) {
    const int end = panel + PANEL;
    if (tid == 0) {
      #pragma unroll
      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
        const int column = panel + column_offset;
        float diagonal = factor[pidx(column, column)] + shift;
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          const float value = factor[pidx(column, k)];
          diagonal = fmaf(-value, value, diagonal);
        }
        factor[pidx(column, column)] =
            sqrtf(fmaxf(diagonal, 1.0e-30f));
        for (int row = column + 1; row < end; ++row) {
          float value = factor[pidx(row, column)];
          #pragma unroll
          for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
            const int k = panel + k_offset;
            if (k >= column) break;
            value = fmaf(-factor[pidx(row, k)],
                         factor[pidx(column, k)], value);
          }
          factor[pidx(row, column)] =
              value / factor[pidx(column, column)];
        }
      }
    }
    __syncthreads();

    for (int row = end + tid; row < N; row += blockDim.x) {
      #pragma unroll
      for (int column_offset = 0; column_offset < PANEL; ++column_offset) {
        const int column = panel + column_offset;
        float value = factor[pidx(row, column)];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          if (k >= column) break;
          value = fmaf(-factor[pidx(row, k)],
                       factor[pidx(column, k)], value);
        }
        factor[pidx(row, column)] =
            value / factor[pidx(column, column)];
      }
    }
    __syncthreads();

    for (int index = tid; index < NN; index += blockDim.x) {
      const int row = index / N;
      const int column = index - row * N;
      if (row >= end && column >= end && row >= column) {
        float value = factor[pidx(row, column)];
        #pragma unroll
        for (int k_offset = 0; k_offset < PANEL; ++k_offset) {
          const int k = panel + k_offset;
          value = fmaf(-factor[pidx(row, k)],
                       factor[pidx(column, k)], value);
        }
        factor[pidx(row, column)] = value;
      }
    }
    __syncthreads();
  }

  const float* source = matrix + (long long)matrix_id * rows * N;
  float* destination = output + (long long)matrix_id * rows * N;
  // A thread owns a complete RHS row.  Keeping its solved prefix in local
  // storage preserves production's k=0..column-1 FMA order while avoiding a
  // second CTA and global factor round trip.
  for (int row = tid; row < rows; row += blockDim.x) {
    float solved[N];
    #pragma unroll 1
    for (int column = 0; column < N; ++column) {
      float value = source[(long long)row * N + column];
      #pragma unroll 1
      for (int k = 0; k < column; ++k)
        value = fmaf(-factor[pidx(column, k)], solved[k], value);
      solved[column] = value / factor[pidx(column, column)];
    }
    #pragma unroll 1
    for (int column = 0; column < N; ++column)
      destination[(long long)row * N + column] = solved[column];
  }
}
'''
    source = (
        source.replace("@N@", str(n))
        .replace("@THREADS@", str(threads))
        .replace("@NAME@", name)
    )
    return source, name


def resident_kernel(n: int):
    threads = {96: 256, 128: 512, 192: 384}[n]
    if n not in _KERNELS:
        source, name = resident_source(n, threads)
        _KERNELS[n] = sub.CUDAKernel(
            sub._fast_nvrtc_compile(source, name), name
        )
    return _KERNELS[n], threads


@torch.no_grad()
def resident_solve(matrix: torch.Tensor, gram: torch.Tensor, ridge: float):
    batch, rows, n = matrix.shape
    kernel, threads = resident_kernel(n)
    output = torch.empty_like(matrix)
    kernel.launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (matrix, gram, output, batch, rows, float(ridge)),
        shared_mem=(n * (n + 1) // 2 + 1) * 4,
    )
    _CALLS.append({"rank": n, "batch": batch, "rows": rows})
    return output


def candidate_cqr(matrix, *, ridge, gram_precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    return resident_solve(matrix, gram, ridge)


@torch.no_grad()
def candidate_cqr96(
    matrix: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
    gram_precision: str = "high",
):
    return candidate_cqr(
        matrix, ridge=ridge, gram_precision=gram_precision
    )


@torch.no_grad()
def candidate_cqr128(
    matrix: torch.Tensor, *, ridge: float, gram_precision: str
):
    return candidate_cqr(
        matrix, ridge=ridge, gram_precision=gram_precision
    )


@torch.no_grad()
def candidate_cqr192(
    matrix: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
    gram_precision: str = "highest",
):
    return candidate_cqr(
        matrix, ridge=ridge, gram_precision=gram_precision
    )


@torch.no_grad()
def candidate_complement(frame: torch.Tensor) -> torch.Tensor:
    batch, n, rank = frame.shape
    if rank not in (96, 128, 192):
        return ORIGINAL_COMPLEMENT(frame)
    eye_rank = torch.eye(
        rank, device=frame.device, dtype=frame.dtype
    ).expand(batch, -1, -1)
    top = frame[:, :rank, :]
    bottom = frame[:, rank:, :]
    system = eye_rank + top.mT
    right_hand_side = bottom.mT
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        inverse_transpose = resident_solve(
            eye_rank.clone(), normal, 0.0
        )
        transform = inverse_transpose @ (
            inverse_transpose.mT @ normal_rhs
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    return sub._rankdef_assemble_fixed_complement(frame, transform)


@contextlib.contextmanager
def patched(candidate: bool):
    if candidate:
        sub._rankdef_cqr96 = candidate_cqr96
        sub._rankdef_cqr128 = candidate_cqr128
        sub._rankdef_cqr192 = candidate_cqr192
        sub._rankdef_householder_complement = candidate_complement
    else:
        sub._rankdef_cqr96 = ORIGINAL_CQR96
        sub._rankdef_cqr128 = ORIGINAL_CQR128
        sub._rankdef_cqr192 = ORIGINAL_CQR192
        sub._rankdef_householder_complement = ORIGINAL_COMPLEMENT
    try:
        yield
    finally:
        sub._rankdef_cqr96 = ORIGINAL_CQR96
        sub._rankdef_cqr128 = ORIGINAL_CQR128
        sub._rankdef_cqr192 = ORIGINAL_CQR192
        sub._rankdef_householder_complement = ORIGINAL_COMPLEMENT


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def route_counts(data: torch.Tensor):
    _, stats = sub._e154_fused_n512_route(data)
    route_ids = torch.empty(
        data.shape[0], device=data.device, dtype=torch.int32
    )
    counts = torch.zeros(9, device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts,
        batch=data.shape[0],
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return route_ids, [int(value) for value in counts.cpu().tolist()]


def lowrank_group(data: torch.Tensor):
    route_ids, counts = route_counts(data)
    return data[route_ids == 0].contiguous(), counts


@torch.no_grad()
def stage(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub._e212_mixed_lowrank512(data)


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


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


def paired(old, new, pairs: int, label: str, lines: list[str]):
    old()
    new()
    new()
    old()
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for arm, function in order:
            row[arm] = elapsed(function)
        old_samples.append(row[False])
        new_samples.append(row[True])
        savings.append(row[False] - row[True])
        text = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"old={row[False]:.6f} new={row[True]:.6f} "
            f"saving={savings[-1]:+.6f}"
        )
        print(text, flush=True)
        lines.append(text)
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "independent_saving_ms": (
            statistics.median(old_samples) - statistics.median(new_samples)
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "production_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


PROFILE_NAMES = (
    "_mixed512_eigh_scheduled",
    "_mixed512_owned_exact_packed",
    "_e214_band32_to_tridiagonal_n512",
    "_band16_repair_twisted512",
    "_e243_band32_sparse_wy_replay",
    "_e212_mixed_lowrank512",
    "_e212_mixed_positive384_eigh",
    "_e212_mixed_lowrank_root_split",
    "_e212_mixed_lowrank_child_split",
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_e204_rankdef_n96_eigh",
    "_e484_mixed_spectrum_pre",
    "_e084_cholesky_orthonormalize256",
    "mixed_qr_active",
    "mixed_dense_fast",
    "mixed_repeated_krylov_eigh",
    "_clustered512_eigh_qr",
    "_e208_dense1024_leaf_eigh",
)


@torch.no_grad()
def nested_profile(data: torch.Tensor):
    originals, records = {}, []
    depth, sequence = {"value": 0}, {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            local_sequence = sequence["value"]
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(
                (
                    local_sequence,
                    local_depth,
                    __name,
                    shape,
                    begin,
                    end,
                )
            )
            return output

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    checker = list(check_implementation(data, output))
    return {
        "total_ms": float(begin.elapsed_time(end)),
        "checker": checker,
        "calls": [
            {
                "sequence": sequence_id,
                "depth": local_depth,
                "name": name,
                "shape": shape,
                "milliseconds": float(start.elapsed_time(stop)),
            }
            for sequence_id, local_depth, name, shape, start, stop in sorted(
                records
            )
        ],
    }


@torch.no_grad()
def cuda_profile(data: torch.Tensor):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)
    ) as profiler:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in profiler.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": count,
            "device_time_ms": microseconds / 1000.0,
        }
        for name, (count, microseconds) in aggregate.items()
    ]
    rows.sort(key=lambda item: item["device_time_ms"], reverse=True)
    return {
        "checker": list(check_implementation(data, output)),
        "top_cuda": rows[:60],
    }


def output_delta(production, candidate):
    vectors = (production[0] - candidate[0]).abs()
    values = (production[1] - candidate[1]).abs()
    return {
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "vectors_max_abs": float(vectors.max().item()),
        "values_max_abs": float(values.max().item()),
        "candidate_finite": bool(
            torch.isfinite(candidate[0]).all().item()
            and torch.isfinite(candidate[1]).all().item()
        ),
    }


@torch.no_grad()
def main():
    lines = []
    environment_start = environment("start")
    data = matrix_for()
    lowrank, counts = lowrank_group(data)
    expected = [86, 0, 52, 51, 248, 43, 35, 83, 42]
    if counts != expected or lowrank.shape[0] != 86:
        raise RuntimeError(f"route drift: {counts} / {lowrank.shape}")

    # Profile the exact frozen parent before candidate compilation/timing.
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(5)]
    dag = nested_profile(data)
    cuda = cuda_profile(data)

    # Compile all three variants before correctness and timing.
    for rank in (96, 128, 192):
        resident_kernel(rank)

    _CALLS.clear()
    production_stage = stage(lowrank, False)
    candidate_stage = stage(lowrank, True)
    stage_check = {
        "production": list(check_implementation(lowrank, production_stage)),
        "candidate": list(check_implementation(lowrank, candidate_stage)),
        "delta": output_delta(production_stage, candidate_stage),
        "resident_calls": list(_CALLS),
    }
    strict = bool(
        stage_check["production"][0]
        and stage_check["candidate"][0]
        and stage_check["delta"]["candidate_finite"]
    )

    stage_timing = None
    parent_check = None
    parent_timing = None
    rotations = []
    if strict:
        stage_timing = paired(
            lambda: stage(lowrank, False),
            lambda: stage(lowrank, True),
            STAGE_PAIRS,
            "stage",
            lines,
        )
    stage_gate = bool(
        stage_timing is not None
        and stage_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
    )
    if stage_gate:
        production_parent = parent(data, False)
        candidate_parent = parent(data, True)
        parent_check = {
            "production": list(check_implementation(data, production_parent)),
            "candidate": list(check_implementation(data, candidate_parent)),
            "delta": output_delta(production_parent, candidate_parent),
        }
        if parent_check["candidate"][0]:
            parent_timing = paired(
                lambda: parent(data, False),
                lambda: parent(data, True),
                PARENT_PAIRS,
                "parent",
                lines,
            )
    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= PARENT_GATE_MS
    )
    if parent_gate:
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            output = parent(local, True)
            checker = list(check_implementation(local, output))
            rotations.append({"rotation": rotation, "checker": checker})
            text = f"rotation={rotation} checker={checker}"
            print(text, flush=True)
            lines.append(text)
            if not checker[0]:
                break

    if not strict:
        decision = "NO_GO_CORRECTNESS"
    elif not stage_gate:
        decision = "NO_GO_STAGE_BELOW_2MS"
    elif not parent_gate:
        decision = "NO_GO_PARENT_BELOW_2MS"
    elif len(rotations) != len(ROTATIONS) or not all(
        item["checker"][0] for item in rotations
    ):
        decision = "NO_GO_ROTATIONS"
    else:
        decision = "GO"

    result = {
        "experiment": "E839 mixed512 resident fixed-rank POTRF+TRSM",
        "measurement_source": str(ARCHIVE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": environment_start,
        "input": {
            "route_counts": counts,
            "lowrank_shape": list(lowrank.shape),
        },
        "production_profile": {
            "timing5": {
                "median_ms": statistics.median(samples),
                "samples_ms": samples,
            },
            "dag": dag,
            "cuda": cuda,
        },
        "candidate": {
            "ranks": [96, 128, 192],
            "ownership": (
                "one CTA keeps packed Cholesky factor in shared memory and "
                "immediately solves every RHS row"
            ),
            "removed": (
                "full lower global write/read and the POTRF-to-TRSM launch "
                "dependency for three CQR checkpoints plus one complement "
                "per rank"
            ),
            "cta_geometry": {
                "96": {"threads": 256, "shared_bytes": (96 * 97 // 2 + 1) * 4},
                "128": {"threads": 512, "shared_bytes": (128 * 129 // 2 + 1) * 4},
                "192": {"threads": 384, "shared_bytes": (192 * 193 // 2 + 1) * 4},
            },
        },
        "stage_check": stage_check,
        "stage_paired": stage_timing,
        "stage_gate_ms": PARENT_GATE_MS,
        "parent_check": parent_check,
        "parent_paired": parent_timing,
        "parent_gate_ms": PARENT_GATE_MS,
        "rotations": rotations,
        "decision": decision,
        "environment_finish": environment("finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.extend(
        [
            f"production_median={statistics.median(samples):.6f}",
            f"stage_check={stage_check}",
            f"stage_timing={stage_timing}",
            f"parent_check={parent_check}",
            f"parent_timing={parent_timing}",
            f"decision={decision}",
        ]
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(json.dumps({
        "stage_check": stage_check,
        "stage_timing": stage_timing,
        "parent_check": parent_check,
        "parent_timing": parent_timing,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
