"""E956: four independent 8-warp B32 wavefront tasks per cluster CTA.

E929's task DAG passes the invariant checker, but maps each tiny 32x32 task
to all 1024 threads and executes a rank's tasks serially.  At a fixed
``block + 3 * column`` level tasks are independent.  This candidate maps the
level over 16 cluster subgroups (four CTAs x four 8-warp groups), gives every
subgroup private shared scratch, and uses a converged 256-thread named
barrier inside each task.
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
NAME = "e956_band32_n1024_cluster4_quad_wavefront"
OUTPUT = ROOT / "results/e956_mixed1024_quad_wavefront_c7652c13.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = e929.SOURCE.replace(e929.NAME, NAME, 1)
    kernel_marker = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1)\n'
        "__launch_bounds__(1024, 1)\n"
    )
    helper = """static __device__ __forceinline__ void task_sync(int subgroup) {
  asm volatile("bar.sync %0, 256;" :: "r"(subgroup + 1) : "memory");
}

"""
    if source.count(kernel_marker) != 1:
        raise RuntimeError("E929 kernel marker changed")
    source = source.replace(kernel_marker, helper + kernel_marker, 1)

    old_locals = """  const int warp = tid >> 5;
  const int lane = tid & 31;
"""
    new_locals = """  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int subgroup = warp >> 3;
  const int local_warp = warp & 7;
  const int local_tid = (local_warp << 5) + lane;
"""
    if source.count(old_locals) != 1:
        raise RuntimeError("E929 thread-local anchor changed")
    source = source.replace(old_locals, new_locals, 1)

    old_shared = """  __shared__ float vector[B];
  __shared__ float projection[MAX_WINDOW];
  __shared__ float scalar;
"""
    new_shared = """  __shared__ float task_vector[4][B];
  __shared__ float task_projection[4][MAX_WINDOW];
  __shared__ float task_scalar[4];
"""
    if source.count(old_shared) != 1:
        raise RuntimeError("E929 shared scratch anchor changed")
    source = source.replace(old_shared, new_shared, 1)

    old_owner = """        const int index = task_index++;
        if ((index & 3) != rank) continue;
"""
    new_owner = """        const int index = task_index++;
        if ((index & 15) != rank * 4 + subgroup) continue;
"""
    if source.count(old_owner) != 1:
        raise RuntimeError("E929 owner anchor changed")
    source = source.replace(old_owner, new_owner, 1)

    # Private subgroup scratch.  Exact scalar dot/reduction instruction order
    # within each warp is unchanged.
    source = source.replace("vector[", "task_vector[subgroup][")
    source = source.replace("projection[", "task_projection[subgroup][")
    source = source.replace(
        "task_task_vector[subgroup][4][B]", "task_vector[4][B]", 1
    ).replace(
        "task_task_projection[subgroup][4][MAX_WINDOW]",
        "task_projection[4][MAX_WINDOW]",
        1,
    )
    source = source.replace(
        "if (lane == 0) scalar = dot;",
        "if (lane == 0) task_scalar[subgroup] = dot;",
    ).replace(
        "diagonal_scalar = scalar;",
        "diagonal_scalar = task_scalar[subgroup];",
    )

    # Eight warps cover a 32-row/column task in four waves.  Linear tile
    # stores assign four elements per subgroup thread.
    source = source.replace("if (warp == 0)", "if (local_warp == 0)")
    source = source.replace(
        "for (int local_column = warp; local_column < previous_width;\n"
        "             local_column += 32)",
        "for (int local_column = local_warp; local_column < previous_width;\n"
        "             local_column += 8)",
    ).replace(
        "for (int local_row = warp; local_row < length; local_row += 32)",
        "for (int local_row = local_warp; local_row < length; local_row += 8)",
    ).replace(
        "for (int local_column = warp; local_column < next_width;\n"
        "             local_column += 32)",
        "for (int local_column = local_warp; local_column < next_width;\n"
        "             local_column += 8)",
    )
    source = source.replace("for (int index2 = tid;", "for (int index2 = local_tid;")
    source = source.replace("index2 += blockDim.x)", "index2 += 256)")

    barriers = source.count("__syncthreads();")
    if barriers != 8:
        raise RuntimeError(f"expected eight E929 task barriers, got {barriers}")
    source = source.replace("__syncthreads();", "task_sync(subgroup);")
    return source


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
    )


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
    baseline_wavefront = e929.chase(band)
    candidate_stage = chase(band)
    equality = {
        "tridiagonal_bitwise_e929": bool(
            torch.equal(baseline_wavefront[0], candidate_stage[0])
        ),
        "reflectors_bitwise_e929": bool(
            torch.equal(baseline_wavefront[1], candidate_stage[1])
        ),
        "tridiagonal_max_abs": float(
            (baseline_wavefront[0] - candidate_stage[0]).abs().amax()
        ),
        "reflector_max_abs": float(
            (baseline_wavefront[1] - candidate_stage[1]).abs().amax()
        ),
    }
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    timing = None
    parent_timing = None
    rotations = []
    decision = "CORRECTNESS_GATE"
    if checker[0]:
        timing = paired(
            lambda: ORIGINAL(band), lambda: chase(band), pairs=12
        )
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
                    pairs=12,
                )
                decision = "PERFORMANCE_GATE"
            else:
                decision = "ROTATION_GATE"
        else:
            decision = "NO_GO_STAGE"
    result = {
        "experiment": "E956 mixed1024 quad B32 task wavefront",
        "submission_sha256": observed,
        "batch": int(band.shape[0]),
        "equality": equality,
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
