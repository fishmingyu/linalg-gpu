"""E1230: n160 solve recompute-for-residency experiment.

Production retains one N-element left LDL diagonal per eigenpair in shared
memory, consuming about 51 KiB per CTA.  This candidate keeps the right LDL
diagonal in the existing global output, recomputes the left recurrence after
the twist is known, and performs MGS directly on the row-major output.  It
therefore removes the large shared q workspace and launches six 256-thread
blocks per SM while preserving Sturm, twisted inverse iteration, and MGS.
"""

from __future__ import annotations

import contextlib
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
OUTPUT = ROOT / "results/e1230_n160_recompute_left_residency.json"
NAME = "e1230_solve160_recompute_left_global_mgs"
ORIGINAL_LEAF = sub._e107_eigh160
ORIGINAL_IMPL = sub._e083_dense512_impl
SHARED_BYTES = (5 * 160 + 16) * 4
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e107_solve160_source().replace(
        sub._E107_SOLVE160_NAME, NAME
    )
    source = source.replace("step < 24", "step < 22")
    source = sub._parallelize_n176_adjacent_mgs(source)
    source = source.replace(
        "__launch_bounds__(384, 4)", "__launch_bounds__(256, 6)", 1
    )

    old_storage = """  float* q = reinterpret_cast<float*>(storage);
  float* v = q + TRI;
  float* w = v + N;
  float* partial = w + N;
  float* scratch = partial + N;
  float* diagonal = scratch + 16;
  float* off_diagonal = diagonal + N;"""
    new_storage = """  float* v = reinterpret_cast<float*>(storage);
  float* w = v + N;
  float* partial = w + N;
  float* scratch = partial + N;
  float* diagonal = scratch + 16;
  float* off_diagonal = diagonal + N;"""
    if source.count(old_storage) != 1:
        raise RuntimeError("storage template drift")
    source = source.replace(old_storage, new_storage, 1)

    begin = source.index("    float* left_diagonal = q + tid * N;")
    end_marker = "    output_l[matrix_id * N + eigen_index] = eigenvalue;"
    end = source.index(end_marker, begin)
    replacement = r'''    float* right_diagonal =
        output_q + matrix_id * N * N + eigen_index;

    // Right LDL recurrence remains in the row-major global output.  Threads
    // for consecutive eigenpairs access consecutive addresses at every row.
    float pivot = diagonal[N - 1] - eigenvalue;
    if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
    right_diagonal[(N - 1) * N] = pivot;
    for (int i = N - 2; i >= 0; --i) {
      pivot = diagonal[i] - eigenvalue -
          off_diagonal[i] * off_diagonal[i] /
              right_diagonal[(i + 1) * N];
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[i * N] = pivot;
    }

    // Find the twist while streaming the left recurrence in registers.  The
    // production path materializes all left pivots, then recomputes the same
    // left division while evaluating gamma.  Keeping only left_previous
    // deletes that materialization without adding work here.
    float left_previous = diagonal[0] - eigenvalue;
    if (fabsf(left_previous) < 1.0e-10f)
      left_previous = copysignf(1.0e-10f, left_previous);
    int twist = 0;
    float minimum_gamma = fabsf(
        left_previous - off_diagonal[0] * off_diagonal[0] /
            right_diagonal[N]);
    for (int i = 1; i < N; ++i) {
      float left_pivot = diagonal[i] - eigenvalue -
          off_diagonal[i - 1] * off_diagonal[i - 1] / left_previous;
      if (fabsf(left_pivot) < 1.0e-10f)
        left_pivot = copysignf(1.0e-10f, left_pivot);
      float gamma = left_pivot;
      if (i + 1 < N)
        gamma -= off_diagonal[i] * off_diagonal[i] /
            right_diagonal[(i + 1) * N];
      if (fabsf(gamma) < minimum_gamma) {
        minimum_gamma = fabsf(gamma);
        twist = i;
      }
      left_previous = left_pivot;
    }

    // Only pivots strictly left of the twist are needed to form the vector.
    // Recompute that prefix into storage whose right suffix is now dead.
    if (twist > 0) {
      pivot = diagonal[0] - eigenvalue;
      if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
      right_diagonal[0] = pivot;
      for (int i = 1; i < twist; ++i) {
        pivot = diagonal[i] - eigenvalue -
            off_diagonal[i - 1] * off_diagonal[i - 1] / pivot;
        if (fabsf(pivot) < 1.0e-10f) pivot = copysignf(1.0e-10f, pivot);
        right_diagonal[i * N] = pivot;
      }
    }
    right_diagonal[twist * N] = 1.0f;
    for (int i = twist - 1; i >= 0; --i)
      right_diagonal[i * N] = -off_diagonal[i] / right_diagonal[i * N] *
          right_diagonal[(i + 1) * N];
    for (int i = twist + 1; i < N; ++i)
      right_diagonal[i * N] = -off_diagonal[i - 1] /
          right_diagonal[i * N] * right_diagonal[(i - 1) * N];
    float norm2 = 0.0f;
    for (int i = 0; i < N; ++i)
      norm2 += right_diagonal[i * N] * right_diagonal[i * N];
    const float inverse_norm = rsqrtf(norm2);
    for (int i = 0; i < N; ++i)
      right_diagonal[i * N] *= inverse_norm;
'''
    source = source[:begin] + replacement + source[end:]

    copy_begin = source.index(
        "  // Preserve the tridiagonal solver's natural ownership:"
    )
    mgs_begin = source.index("  // Adjacent close pairs form a path.", copy_begin)
    source = source[:copy_begin] + """  // Publish inverse-iteration columns before cross-rank MGS.
  __threadfence();
  cluster.sync();
  float* owned_q = output_q + matrix_id * N * N + first_row;

""" + source[mgs_begin:]

    source = source.replace(
        "q[row * HALF + local_eigen - 1]",
        "owned_q[row * N + local_eigen - 1]",
    ).replace(
        "q[row * HALF + local_eigen]",
        "owned_q[row * N + local_eigen]",
    )

    boundary_old = """  float* q0 = cluster.map_shared_rank(q, 0);
  float* q1 = cluster.map_shared_rank(q, 1);"""
    boundary_new = """  float* q0 = output_q + matrix_id * N * N;
  float* q1 = q0 + HALF;"""
    if source.count(boundary_old) != 1:
        raise RuntimeError("boundary pointer template drift")
    source = source.replace(boundary_old, boundary_new, 1)
    source = source.replace(
        "q0[row * HALF + HALF - 1] * q1[row * HALF]",
        "q0[row * N + HALF - 1] * q1[row * N]",
        1,
    )
    source = source.replace(
        "q[row * HALF] = (q[row * HALF] -\n"
        "            dot * q0[row * HALF + HALF - 1]) * inverse_norm;",
        "owned_q[row * N] = (owned_q[row * N] -\n"
        "            dot * q0[row * N + HALF - 1]) * inverse_norm;",
        1,
    )

    final_begin = source.index(
        "  // Sturm bisection emits ascending eigenvalues.  Store each CTA's"
    )
    final_sync = source.index("  cluster.sync();", final_begin)
    source = source[:final_begin] + source[final_sync:]
    return source


@lru_cache(maxsize=1)
def solve_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate_leaf(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    sub._e1008_reduce160_block2_kernel().launch(
        (batch, 1, 1),
        (320, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E1008_REDUCE160_BLOCK2_SHARED,
    )
    solve_kernel().launch_pdl(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def patched(enabled, audit=False):
    calls = {"leaf_rows": 0, "safe_impl_rows": 0}

    def leaf(value):
        calls["leaf_rows"] += int(value.shape[0])
        return candidate_leaf(value) if enabled else ORIGINAL_LEAF(value)

    def impl(value, *, safe_split):
        if safe_split:
            calls["safe_impl_rows"] += int(value.shape[0])
        return ORIGINAL_IMPL(value, safe_split=safe_split)

    sub._e107_eigh160 = leaf
    if audit:
        sub._e083_dense512_impl = impl
    try:
        yield calls
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF
        sub._e083_dense512_impl = ORIGINAL_IMPL


@torch.no_grad()
def run(data, enabled, audit=False):
    with patched(enabled, audit) as calls:
        output = sub.custom_kernel(data)
    return output, dict(calls)


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture(data):
    holder = []

    def leaf(value):
        holder.append(value.detach().clone())
        return ORIGINAL_LEAF(value)

    sub._e107_eigh160 = leaf
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF
    if len(holder) != 1:
        raise RuntimeError(f"leaf capture count {len(holder)}")
    return holder[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    leaves = capture(data)
    production_leaf = ORIGINAL_LEAF(leaves)
    candidate = candidate_leaf(leaves)
    differences = {
        "q_max_abs": float((production_leaf[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production_leaf[1] - candidate[1]).abs().amax()),
    }
    stage = paired(lambda: ORIGINAL_LEAF(leaves), lambda: candidate_leaf(leaves), 32)
    output, calls = run(data, True, True)
    checker = list(check_implementation(data, output))
    del output
    parent = None
    rotations = []
    decision = "NO_GO_STAGE"
    if checker[0] and calls["safe_impl_rows"] == 0 and stage["paired_saving_median_ms"] >= 0.20:
        parent = paired(lambda: run(data, False)[0], lambda: run(data, True)[0], 32)
        decision = "NO_GO_PARENT"
        if parent["paired_saving_median_ms"] >= 0.15:
            decision = "PROMOTE_TO_ROTATIONS"
            for rotation in ROTATIONS:
                local = matrix(rotation)
                result, local_calls = run(local, True, True)
                check = list(check_implementation(local, result))
                rotations.append({"rotation": rotation, "checker": check, "calls": local_calls})
                if not check[0] or local_calls["safe_impl_rows"]:
                    decision = "NO_GO_ROTATION"
                    break
    result = {
        "experiment": "E1230 n160 recompute-left residency",
        "submission_sha256": EXPECTED,
        "candidate_shared_bytes": SHARED_BYTES,
        "differences": differences,
        "stage_timing": stage,
        "checker": checker,
        "calls": calls,
        "parent_timing": parent,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
