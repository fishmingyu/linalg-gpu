"""BW460: two-color cluster repair for mixed512's band subgroup.

The REPAIR_SOURCE-derived n352 helper is dead in the current geometric leaf,
so its parent Amdahl exposure is zero.  Mixed512's band51 route still spends
about 0.27 ms in the ordered cluster8 adjacent repair.  This research-only
candidate repairs four disjoint pairs per cluster wave, preserving the gap
gate and FP32 row algebra.  It uses only the default CUDA queue and does not
edit ``submission.py``.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
from pathlib import Path
import statistics
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SPEC = (640, 512, 2, 770001, "mixed")
ROTATIONS = (17, 5907, 99173, 20260703)
NAME = "bw460_band16_repair512_cluster8_two_color_w4"
SHARED_BYTES = (64 * 513 + 4 + 512) * 4


def candidate_source() -> str:
    source = sub._BAND16_REPAIR512_SOURCE.replace(
        sub._BAND16_REPAIR512_NAME, NAME
    )
    source = source.replace(
        "float* repair_flags = partial + 1;",
        "float* repair_flags = partial + 4;",
        1,
    )
    begin = source.index("  // Ordered adjacent MGS")
    end = source.index(
        "  for (int index = tid; index < ROWS * N;", begin
    )
    two_color = r'''  // Four warps own four disjoint path edges per wave.
  // Two parity colors preserve all dependencies between adjacent edges.
  const int repair_warp = tid >> 5;
  const int repair_lane = tid & 31;
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    for (int first_column = 1 + parity;
         first_column < N; first_column += 8) {
      const int column = first_column + 2 * repair_warp;
      const bool active = column < N && repair_flags[column] != 0.0f;
      float local_dot = 0.0f;
      if (active) {
        local_dot = q[repair_lane * PITCH + column - 1]
            * q[repair_lane * PITCH + column]
            + q[(repair_lane + 32) * PITCH + column - 1]
            * q[(repair_lane + 32) * PITCH + column];
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        local_dot += __shfl_down_sync(0xffffffffu, local_dot, offset);
      if (repair_lane == 0) partial[repair_warp] = local_dot;
      cluster.sync();
      if (rank == 0 && repair_lane == 0) {
        float dot = 0.0f;
        #pragma unroll
        for (int owner = 0; owner < 8; ++owner) {
          float* remote = cluster.map_shared_rank(partial, owner);
          dot += remote[repair_warp];
        }
        partial[repair_warp] = dot;
      }
      cluster.sync();
      if (active) {
        const float dot = partial0[repair_warp];
        const float inverse = rsqrtf(
            fmaxf(1.0f - dot * dot, 1.0e-12f));
        q[repair_lane * PITCH + column] =
            (q[repair_lane * PITCH + column]
             - dot * q[repair_lane * PITCH + column - 1]) * inverse;
        q[(repair_lane + 32) * PITCH + column] =
            (q[(repair_lane + 32) * PITCH + column]
             - dot * q[(repair_lane + 32) * PITCH + column - 1]) * inverse;
      }
      __syncthreads();
    }
    cluster.sync();
  }

'''
    return source[:begin] + two_color + source[end:]


@functools.cache
def candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
    )


@torch.no_grad()
def candidate_repair(vectors: torch.Tensor, values: torch.Tensor, gap: float):
    output = torch.empty_like(vectors)
    candidate_kernel().launch(
        (vectors.shape[0] * 8, 1, 1),
        (128, 1, 1),
        (vectors, values, output, vectors.shape[0], float(gap)),
        shared_mem=SHARED_BYTES,
    )
    return output


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub._band16_repair_twisted512
    sub._band16_repair_twisted512 = (
        lambda vectors, values, *, gap: candidate_repair(vectors, values, gap)
    )
    try:
        yield
    finally:
        sub._band16_repair_twisted512 = original


def matrix_for(declared_seed: int = SPEC[3]):
    batch, n, cond, _, case = SPEC
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def capture_repair_input(matrix: torch.Tensor):
    original = sub._band16_repair_twisted512
    captured = {}

    def wrapper(vectors, values, *, gap):
        # Only the public mixed band subgroup reaches this call in the actual
        # route.  Retain references; their producers are complete on queue.
        captured["vectors"] = vectors
        captured["values"] = values
        captured["gap"] = gap
        return original(vectors, values, gap=gap)

    sub._band16_repair_twisted512 = wrapper
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._band16_repair_twisted512 = original
    if not captured:
        raise RuntimeError("mixed512 did not call band16 repair")
    return captured["vectors"], captured["values"], captured["gap"]


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    for _ in range(3):
        baseline()
        candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        deltas.append(local["candidate"] - local["production"])
        print(pair, local, flush=True)
    production = statistics.median(samples["production"])
    variant = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": variant,
        "speedup": production / variant,
        "reduction_percent": 100.0 * (1.0 - variant / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


@torch.no_grad()
def checker(matrix: torch.Tensor):
    try:
        output = parent_call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--repair-pairs", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw460_band512_two_color_repair.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW460 requires default CUDA queue")
    matrix = matrix_for()
    vectors, values, gap = capture_repair_input(matrix)
    production_output = sub._band16_repair_twisted512(
        vectors, values, gap=gap
    )
    variant_output = candidate_repair(vectors, values, gap)
    torch.cuda.synchronize()
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "phase_audit": {
            "n352_repair_parent_calls": 0,
            "n352_decision": "dead helper in current geometric leaf",
            "mixed512_ordered_repair_prior_ms": 0.27033600211143494,
            "mixed512_parent_clean_ms": 50.163281,
            "mixed512_maximum_amdahl_fraction": 0.005389,
        },
        "captured_shape": list(vectors.shape),
        "max_abs_difference": float(
            (variant_output - production_output).abs().amax()
        ),
        "mean_abs_difference": float(
            (variant_output - production_output).abs().mean()
        ),
        "repair_timing": paired(
            lambda: sub._band16_repair_twisted512(vectors, values, gap=gap),
            lambda: candidate_repair(vectors, values, gap),
            args.repair_pairs,
        ),
        "checker": checker(matrix),
        "parent_timing": paired(
            lambda: parent_call(matrix, False),
            lambda: parent_call(matrix, True),
            args.pairs,
        ),
        "rotations": [],
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        declared = _combine(SPEC[3], global_seed)
        local = matrix_for(declared)
        checked = checker(local)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "checker": checked,
            }
        )
        print("rotation", global_seed, checked["passed"], flush=True)
    result["decision"] = (
        "promote for integration audit"
        if result["checker"]["passed"]
        and all(row["checker"]["passed"] for row in result["rotations"])
        and result["parent_timing"]["speedup"] >= 1.005
        else "close: checker or half-percent parent gate failed"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "repair": result["repair_timing"],
                "parent": result["parent_timing"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
