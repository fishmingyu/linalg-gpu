"""E955: asynchronous DSM wavefront for the mixed1024 B32 chase.

E929 established a correctness-passing task DAG, but synchronized all four
cluster CTAs after every ``block + 3 * column`` level.  This prototype keeps
that DAG and replaces the roughly 3N cluster barriers with two point-to-point
predecessor waits per task.  Spatial block ``k`` is owned by rank ``k % 4``;
completion flags live in the owner's distributed shared memory.

This is a research-only in-process patch.  It never mutates submission.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e929_mixed1024_wavefront_b32 as e929
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4"
NAME = "e955_band32_n1024_cluster4_async_wavefront"
OUTPUT = ROOT / "results/e955_mixed1024_async_wavefront_c7652c13.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = e929.SOURCE.replace(e929.NAME, NAME, 1)

    old_shared = """  __shared__ float scalar;

  // The final sweep is c=N-3, b=0, hence time=3*(N-3).
"""
    new_shared = """  __shared__ float scalar;
  // Rank r owns flags for blocks r, r+4, ... .  1024*8 entries cover
  // all (column, block/4) pairs and consume 32 KiB per CTA.
  __shared__ int completion[1024 * 8];
  for (int item = tid; item < 1024 * 8; item += blockDim.x)
    completion[item] = 0;
  cluster.sync();

  // The final sweep is c=N-3, b=0, hence time=3*(N-3).
"""
    if source.count(old_shared) != 1:
        raise RuntimeError("E929 shared-memory anchor changed")
    source = source.replace(old_shared, new_shared, 1)

    old_owner = """        const int index = task_index++;
        if ((index & 3) != rank) continue;

        const int support_start = output_column + 1 + block * B;
"""
    new_owner = """        ++task_index;
        if ((block & 3) != rank) continue;

        // The same-column chain predecessor is (c,k-1).  All writes from
        // the preceding column that can touch this task's three-tile window
        // are transitively complete after the latest valid (c-1,k+2) task.
        // Sequentially-consistent DSM atomics provide the release/acquire
        // edge for the global matrix writes without a whole-cluster barrier.
        if (tid == 0) {
          if (block > 0) {
            const int predecessor = block - 1;
            int* remote = cluster.map_shared_rank(
                completion, predecessor & 3);
            const int flag = output_column * 8 + (predecessor >> 2);
            while (atomicAdd(remote + flag, 0) == 0) __nanosleep(64);
          }
          if (output_column > 0) {
            const int previous_remaining = N - output_column - 1;
            const int previous_blocks =
                (previous_remaining + B - 1) / B;
            const int predecessor = min(block + 2, previous_blocks - 1);
            if (predecessor >= 0) {
              int* remote = cluster.map_shared_rank(
                  completion, predecessor & 3);
              const int flag =
                  (output_column - 1) * 8 + (predecessor >> 2);
              while (atomicAdd(remote + flag, 0) == 0) __nanosleep(64);
            }
          }
        }
        __syncthreads();
        // Diagnostic-strength acquire.  If this restores the E929 result,
        // the next experiment can narrow it to a cluster-scope PTX fence.
        __threadfence();

        const int support_start = output_column + 1 + block * B;
"""
    if source.count(old_owner) != 1:
        raise RuntimeError("E929 task-owner anchor changed")
    source = source.replace(old_owner, new_owner, 1)

    old_tail = """        __syncthreads();
    }
    // Publish the complete independent level before any successor begins.
    cluster.sync();
  }
}
"""
    new_tail = """        // Every writer publishes its matrix stores before
        // the CTA leader releases the task flag.  This is intentionally
        // stronger than the eventual cluster-scope implementation.
        __threadfence();
        __syncthreads();
        if (tid == 0) {
          const int flag = output_column * 8 + (block >> 2);
          atomicExch(completion + flag, 1);
        }
    }
  }
  // Keep every rank's DSM allocation alive until the whole DAG finishes.
  cluster.sync();
}
"""
    if source.count(old_tail) != 1:
        raise RuntimeError("E929 wavefront tail changed")
    return source.replace(old_tail, new_tail, 1)


@sub.memo(maxsize=1)
def kernel():
    source = candidate_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def common_band(matrix: torch.Tensor):
    return e929.common_band(matrix)


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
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


def paired(base, candidate, pairs=12):
    base(); candidate(); candidate(); base(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        if index & 1:
            new = elapsed(candidate); old = elapsed(base)
        else:
            old = elapsed(base); new = elapsed(candidate)
        a.append(old); b.append(new); savings.append(old - new)
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    band = common_band(matrix)
    baseline_stage = ORIGINAL(band)
    candidate_stage = chase(band)
    indices = torch.arange(1024, device=band.device)
    outside = (indices[:, None] - indices[None, :]).abs() > 1
    stage = {
        "batch": int(band.shape[0]),
        "max_difference_from_production": float(
            (baseline_stage[0] - candidate_stage[0]).abs().amax()
        ),
        "max_off_tridiagonal": float(
            candidate_stage[0][:, outside].abs().amax()
        ),
        "production_max_off_tridiagonal": float(
            baseline_stage[0][:, outside].abs().amax()
        ),
        "finite": bool(torch.isfinite(candidate_stage[0]).all()),
    }
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    timing = None
    parent_timing = None
    rotations = []
    decision = "CORRECTNESS_GATE"
    if checker[0]:
        timing = paired(lambda: ORIGINAL(band), lambda: chase(band), 12)
        if timing["candidate_median_ms"] <= 18.0:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                local = matrix_for(rotation)
                local_checker = list(
                    check_implementation(local, parent(local, True))
                )
                rotations.append(
                    {"rotation": rotation, "checker": local_checker}
                )
                if not local_checker[0]:
                    break
            if len(rotations) == 8 and all(x["checker"][0] for x in rotations):
                parent_timing = paired(
                    lambda: parent(matrix, False),
                    lambda: parent(matrix, True),
                    12,
                )
                decision = "PERFORMANCE_GATE"
            else:
                decision = "ROTATION_GATE"
        else:
            decision = "NO_GO_STAGE"
    result = {
        "experiment": "E955 mixed1024 asynchronous B32 task wavefront",
        "submission_sha256": observed,
        "stage_diagnostics": stage,
        "checker": checker,
        "stage_timing": timing,
        "rotations": rotations,
        "parent_timing": parent_timing,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
