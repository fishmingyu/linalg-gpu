"""True active352 CUDA completion for geometric1024.

The production path pads a rank-352 basis with 32 coordinate columns and
factors two 192-column compact-WY panels.  This prototype keeps the first
panel unchanged and factors the second as 96+64, yielding a V160/T160 node.
It then replays V160 followed by V192 and retains the production Newton step.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw440_geometric_completion_profile import make_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 780007
ROTATIONS = (17, 5907, 99173, 20260703)
LEFT_NAME = "active352_qr_left96_rows832_parent160"
RIGHT_NAME = "active352_qr_right64_rows736_parent160"
T64_NAME = "active352_qr_t64"
T160_NAME = "active352_qr_assemble_t160"
ORIGINAL_GEOMETRIC = sub._lowrank_geometric352_eigh


def left_source():
    source = sub._n1024_rhh_direct_source(False)
    if source.count("qr2_gau_n1024_p2") != 1:
        raise RuntimeError("n1024 p2 wrapper changed")
    source = source.replace("qr2_gau_n1024_p2", LEFT_NAME, 1)
    old32 = "v_fp32 += (long long)batch * ROWS * 192;"
    old16 = "v_fp16 += (long long)batch * ROWS * 192;"
    if source.count(old32) != 1 or source.count(old16) != 1:
        raise RuntimeError("left direct-parent stride changed")
    return source.replace(old32, old32.replace("192", "160")).replace(
        old16, old16.replace("192", "160")
    )


def right_source():
    source = sub._n1024_rhh_direct_source(True)
    if source.count("qr2_gau_n1024_p3") != 1:
        raise RuntimeError("n1024 p3 wrapper changed")
    source = source.replace("qr2_gau_n1024_p3", RIGHT_NAME, 1)
    old_call = "qr2_gau_panel_body<736, 96, 1024, 4>"
    if source.count(old_call) != 1:
        raise RuntimeError("right p3 body changed")
    source = source.replace(
        old_call, "qr2_gau_panel_body<736, 64, 1024, 4>", 1
    )
    old32 = "v_fp32 += (long long)batch * PROWS * 192;"
    old16 = "v_fp16 += (long long)batch * PROWS * 192;"
    if source.count(old32) != 1 or source.count(old16) != 1:
        raise RuntimeError("right direct-parent stride changed")
    return source.replace(old32, old32.replace("192", "160")).replace(
        old16, old16.replace("192", "160")
    )


T64_WRAPPER = rf'''
extern "C" __global__ __launch_bounds__(512, 1)
void {T64_NAME}(const float* gram, const float* tau, float* output,
                long long tau_stride) {{
  constexpr int N = 64;
  const int batch = blockIdx.x;
  const float* gram_b = gram + (long long)batch * N * N;
  const float* tau_b = tau + batch * tau_stride;
  float* out_b = output + (long long)batch * N * N;
  extern __shared__ float storage[];
  float* lower = storage;
  float* inverse = lower + N * N;
  float* mid = inverse + N * N;
  build_t64_block(
      gram_b, tau_b, out_b, lower, inverse, mid, N, N, 0, 0);
}}
'''


T160_SOURCE = rf'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(256, 1)
void {T160_NAME}(const float* t0, const float* t1, const float* bottom,
                 float* output, int batch) {{
  constexpr int LEFT = 96;
  constexpr int RIGHT = 64;
  constexpr int N = 160;
  const int matrix = blockIdx.x;
  if (matrix >= batch) return;
  t0 += (long long)matrix * LEFT * LEFT;
  t1 += (long long)matrix * RIGHT * RIGHT;
  bottom += (long long)matrix * RIGHT * LEFT;
  output += (long long)matrix * N * N;
  for (int index = threadIdx.x; index < N * N; index += blockDim.x) {{
    const int row = index / N;
    const int column = index - row * N;
    float value = 0.0f;
    if (row < LEFT && column < LEFT)
      value = t0[row * LEFT + column];
    else if (row >= LEFT && column < LEFT)
      value = -bottom[(row - LEFT) * LEFT + column];
    else if (row >= LEFT && column >= LEFT)
      value = t1[(row - LEFT) * RIGHT + column - LEFT];
    output[index] = value;
  }}
}}
'''


@functools.cache
def left_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(left_source(), LEFT_NAME), LEFT_NAME
    )


@functools.cache
def right_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(right_source(), RIGHT_NAME), RIGHT_NAME
    )


@functools.cache
def t64_kernel():
    source = sub._N352_GAU_T_SOURCE + T64_WRAPPER
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, T64_NAME), T64_NAME
    )


@functools.cache
def t160_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(T160_SOURCE, T160_NAME), T160_NAME
    )


@torch.no_grad()
def factor_leaf96(h, tau, parent_v, parent_h):
    batch = h.shape[0]
    rows = 832
    panel = h[:, 192:, 192:288]
    panel_tau = tau[:, 192:288]
    left_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
    )
    v = parent_v[:, :, :96]
    vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        (batch, 1, 1),
        (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=36864,
    )
    mid = torch.bmm(
        gram[:, 64:, :64], triangular[:, :64, :64]
    )
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        mid,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return v, vh, triangular


@torch.no_grad()
def factor_leaf64(h, tau, parent_v, parent_h):
    batch = h.shape[0]
    rows = 736
    panel = h[:, 288:, 288:352]
    panel_tau = tau[:, 288:352]
    right_kernel().launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (panel, panel, panel_tau, parent_v, parent_h),
        shared_mem=(rows * 32 + 64) * 4 + 64 * 8,
    )
    v = parent_v[:, 96:, 96:160]
    vh = parent_h[:, 96:, 96:160]
    gram = torch.bmm(vh.mT, vh, out_dtype=torch.float32)
    triangular = torch.empty_like(gram)
    t64_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (gram, panel_tau, triangular, int(tau.stride(0))),
        shared_mem=3 * 64 * 64 * 4,
    )
    return v, vh, triangular


@torch.no_grad()
def factor_pair160(h, tau):
    batch = h.shape[0]
    rows = 832
    v160 = torch.empty(
        (batch, 160, rows), device=h.device
    ).transpose(1, 2)
    h160 = torch.empty(
        (batch, 160, rows), device=h.device, dtype=torch.float16
    ).transpose(1, 2)
    v160.zero_()
    h160.zero_()
    v0, h0, t0 = factor_leaf96(h, tau, v160, h160)
    right_panel = h[:, 192:, 288:352]
    transformed = t0 @ (v0.mT @ right_panel)
    torch.baddbmm(
        right_panel,
        h0,
        transformed.half(),
        beta=1.0,
        alpha=-1.0,
        out=right_panel,
        out_dtype=torch.float32,
    )
    v1, h1, t1 = factor_leaf64(h, tau, v160, h160)
    cross = torch.bmm(h0[:, 96:, :].mT, h1, out_dtype=torch.float32)
    bottom = (t1 @ cross.mT) @ t0
    t160 = torch.empty((batch, 160, 160), device=h.device)
    t160_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (t0, t1, bottom, t160, batch),
    )
    return v160, t160


@torch.no_grad()
def active352_completion(
    matrix: torch.Tensor,
    *,
    newton_steps: int = 1,
    newton_precision: str = "high",
):
    if matrix.shape[-2:] != (1024, 352):
        raise ValueError("active352 completion requires [...,1024,352]")
    batch = matrix.shape[0]
    h = torch.empty((batch, 1024, 1024), device=matrix.device)
    h[:, :, :352] = matrix
    tau = torch.empty((batch, 1024), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        first = sub._factor_pair(None, h, tau, 0, 0, 352)
        second_v, second_t = factor_pair160(h, tau)
        result = sub._e392_batched_identity1024(batch, matrix.device)
        first_replay = True
        for offset, reflector, triangular in reversed(
            ((0, first[0], first[1]), (192, second_v, second_t))
        ):
            active = result[:, offset:, offset:] if offset else result
            projection = (
                reflector.mT if first_replay else reflector.mT @ active
            )
            active -= reflector @ (triangular.mT @ projection)
            first_replay = False
        torch.set_float32_matmul_precision(newton_precision)
        for _ in range(newton_steps):
            gram = result.mT @ result
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


def compile_geometric_candidate():
    source = inspect.getsource(ORIGINAL_GEOMETRIC).replace(
        "def _lowrank_geometric352_eigh(",
        "def active352_geometric_eigh(",
        1,
    )
    old = '''        seed = torch.empty(
            (batch, n, padded_rank),
            device=data.device,
            dtype=torch.float32,
        )
        seed[:, :, :rank] = basis
        seed[:, :, rank:] = eye[:, :, rank:padded_rank]
        full_basis = compact_wy_orthogonalize_1024x384(
            None,
            seed,
            complete=True,
            newton_steps=1,
            newton_precision="high",
            paired_replay=True,
        )'''
    new = '''        full_basis = active352_completion(
            basis.contiguous(),
            newton_steps=1,
            newton_precision="high",
        )'''
    if source.count(old) != 1:
        raise RuntimeError("geometric completion call changed")
    namespace = dict(sub.__dict__)
    namespace["active352_completion"] = active352_completion
    exec(source.replace(old, new, 1), namespace)
    return namespace["active352_geometric_eigh"]


ACTIVE_GEOMETRIC = compile_geometric_candidate()


@contextlib.contextmanager
def patched():
    original = sub._lowrank_geometric352_eigh
    sub._lowrank_geometric352_eigh = ACTIVE_GEOMETRIC
    try:
        yield
    finally:
        sub._lowrank_geometric352_eigh = original


def data_for(seed):
    return generate_input(
        60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
    )


@torch.no_grad()
def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def checks(data):
    with patched():
        direct = ACTIVE_GEOMETRIC(data)
        parent_output = sub.custom_kernel(data)
    return {
        "direct": check_implementation(data, direct),
        "parent": check_implementation(data, parent_output),
    }


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def paired(baseline, candidate, pairs):
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"padded384": [], "active352": []}
    deltas = []
    for pair in range(pairs):
        order = (("padded384", baseline), ("active352", candidate))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["active352"] - local["padded384"])
    old = statistics.median(samples["padded384"])
    new = statistics.median(samples["active352"])
    return {
        "pairs": pairs,
        "padded384_median_ms": old,
        "active352_median_ms": new,
        "improvement_fraction": 1.0 - new / old,
        "saving_ms": old - new,
        "paired_delta_median_ms": statistics.median(deltas),
        "active352_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")
    submission_hash = hashlib.sha256(
        (ROOT / "submission.py").read_bytes()
    ).hexdigest()
    if submission_hash != "b9a6cc950aa02163d6e6f51496f66a0339e5d29f81502c3a55561bf43ffe1549":
        raise RuntimeError(f"unexpected submission hash {submission_hash}")

    padded_seed = make_seed()
    basis = padded_seed[:, :, :352].contiguous()
    alternate = padded_seed.clone()
    generator = torch.Generator(device=alternate.device)
    generator.manual_seed(352)
    alternate[:, :, 352:] = torch.randn(
        alternate[:, :, 352:].shape,
        device=alternate.device,
        generator=generator,
    )
    production = sub.compact_wy_orthogonalize_1024x384(
        None, padded_seed, complete=True, newton_steps=1,
        newton_precision="high", paired_replay=True,
    )
    production_alt = sub.compact_wy_orthogonalize_1024x384(
        None, alternate, complete=True, newton_steps=1,
        newton_precision="high", paired_replay=True,
    )
    candidate = active352_completion(basis)
    # Separate the left-looking QR/replay claim from the following global
    # Newton correction, which can mix tiny complement leakage back into the
    # leading columns.
    production_raw = sub.compact_wy_orthogonalize_1024x384(
        None, padded_seed, complete=True, newton_steps=0,
        newton_precision="high", paired_replay=True,
    )
    production_alt_raw = sub.compact_wy_orthogonalize_1024x384(
        None, alternate, complete=True, newton_steps=0,
        newton_precision="high", paired_replay=True,
    )
    candidate_raw = active352_completion(basis, newton_steps=0)
    torch.cuda.synchronize()
    identity = torch.eye(1024, device=basis.device)
    numerical = {
        "pre_newton_padded_trailing_change_top352_max_abs": float(
            (production_alt_raw[:, :, :352] - production_raw[:, :, :352])
            .abs()
            .amax()
        ),
        "pre_newton_active_vs_padded_top352_max_abs": float(
            (candidate_raw[:, :, :352] - production_raw[:, :, :352])
            .abs()
            .amax()
        ),
        "padded_trailing_change_top352_max_abs": float(
            (production_alt[:, :, :352] - production[:, :, :352])
            .abs()
            .amax()
        ),
        "active_vs_padded_top352_max_abs": float(
            (candidate[:, :, :352] - production[:, :, :352])
            .abs()
            .amax()
        ),
        "active_vs_padded_top352_abs_max": float(
            (candidate[:, :, :352].abs() - production[:, :, :352].abs())
            .abs()
            .amax()
        ),
        "active_vs_padded_complete_max_abs": float(
            (candidate - production).abs().amax()
        ),
        "padded_orthogonality_max": float(
            (production.mT @ production - identity).abs().amax()
        ),
        "active_orthogonality_max": float(
            (candidate.mT @ candidate - identity).abs().amax()
        ),
        "finite": bool(torch.isfinite(candidate).all()),
    }
    stage = paired(
        lambda: sub.compact_wy_orthogonalize_1024x384(
            None, padded_seed, complete=True, newton_steps=1,
            newton_precision="high", paired_replay=True,
        ),
        lambda: active352_completion(basis),
        32,
    )
    actual = data_for(benchmark_input_seed(DECLARED_SEED))
    actual_checks = checks(actual)
    parent_timing = paired(
        lambda: parent(actual, False), lambda: parent(actual, True), 36
    )
    rotations = []
    for global_seed in ROTATIONS:
        seed = _combine(DECLARED_SEED, global_seed)
        row = {
            "global_seed": global_seed,
            "combined_seed": seed,
            **checks(data_for(seed)),
        }
        rotations.append(row)
        print("rotation", global_seed, row, flush=True)
    raw99173 = {"seed": 99173, **checks(data_for(99173))}
    all_checks = (
        actual_checks["direct"][0]
        and actual_checks["parent"][0]
        and all(
            row["direct"][0] and row["parent"][0] for row in rotations
        )
        and raw99173["direct"][0]
        and raw99173["parent"][0]
    )
    stable_stage = (
        stage["improvement_fraction"] >= 0.10
        and stage["paired_delta_median_ms"] < 0.0
        and stage["active352_faster_pairs"] >= 20
    )
    stable_parent = (
        parent_timing["improvement_fraction"] >= 0.005
        and parent_timing["paired_delta_median_ms"] < 0.0
        and parent_timing["active352_faster_pairs"] >= 22
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_sha256": submission_hash,
        "candidate": (
            "true active352 completion: unchanged V192/T192 first panel, "
            "CUDA 96+64 V160/T160 second panel, paired replay, one Newton"
        ),
        "numerical": numerical,
        "stage_timing": stage,
        "actual_checks": actual_checks,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "raw99173": raw99173,
        "submission_modified": False,
    }
    result["decision"] = (
        "propose route-local integration"
        if numerical["finite"] and all_checks and stable_stage and stable_parent
        else "close: numerical, stage, parent, or robustness gate failed"
    )
    print("numerical", numerical, flush=True)
    print("stage", stage, flush=True)
    print("actual", actual_checks, flush=True)
    print("parent", parent_timing, flush=True)
    print("raw99173", raw99173, flush=True)
    print("decision", result["decision"], flush=True)
    path = ROOT / "results" / "geometric_active352_completion.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
