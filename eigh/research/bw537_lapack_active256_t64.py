"""Current-hash audit of compact active-256 completion with owned T64.

This is research-only: it monkey-patches ``mixed_qr_active`` and never edits
``submission.py``.  The candidate combines the previously measured compact
512x256 panel storage with the production warp-owned T64 dependency builder,
so the last 64-column panel no longer pads its Gram/T matrices to 96x96 or
launches the vacuous 32x64 coupling GEMM.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e487_lapack_compact_qr256 import kernels as compact_panel_kernels
from utils import clear_l2_cache


FROZEN_HASH = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
ACTUAL_SEED = 780001
ROTATION_SEEDS = (17, 5907, 99173, 20260703)
ORIGINAL = sub.mixed_qr_active


def submission_hash() -> str:
    with open("submission.py", "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


@torch.no_grad()
def active256_t64(matrix: torch.Tensor, *, complete: bool, module=None):
    if matrix.shape[1:] != (512, 256) or not complete:
        return ORIGINAL(matrix, complete=complete, module=module)

    batch = matrix.shape[0]
    source = matrix.contiguous()
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = compact_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, width in enumerate((96, 96, 64)):
            rows = 512 - offset
            v32 = h.new_empty(batch, width, rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, rows, dtype=torch.float16
            ).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1),
                ((width // 8) * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
                # Warp-owned fixed dependency solve.  Unlike the generic
                # path, this writes an actual 64x64 T and needs no padded
                # 96x96 zero fill or 32x64 coupling GEMM.
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=trailing_output,
                    out_dtype=torch.float32,
                )
            source = h
            offset += width

        q = sub._e162_batched_identity512(batch, matrix.device)
        first_replay = True
        for offset, v32, triangular in reversed(nodes):
            if offset:
                active = q[:, offset:, offset:]
                transformed = (
                    triangular.mT @ v32.mT
                    if first_replay
                    else triangular.mT @ (v32.mT @ active)
                )
            else:
                active = q
                transformed = triangular.mT @ (v32.mT @ active)
            torch.baddbmm(
                active,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active,
            )
            first_replay = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched():
    sub.mixed_qr_active = active256_t64
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL


def lapack_input(seed: int) -> torch.Tensor:
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(seed),
        "lapack_dense_even_spectrum",
    )


def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


def paired(functions, repeats: int):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    deltas = []
    for repeat in range(repeats):
        order = (
            ("production", "candidate")
            if repeat % 2 == 0
            else ("candidate", "production")
        )
        current = {}
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = functions[name]()
            end.record()
            end.synchronize()
            elapsed = begin.elapsed_time(end)
            samples[name].append(elapsed)
            current[name] = elapsed
            del output
        deltas.append(current["production"] - current["candidate"])
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(items) for name, items in samples.items()
        },
        "paired_savings_ms": deltas,
        "median_paired_saving_ms": statistics.median(deltas),
        "wins": sum(delta > 0.0 for delta in deltas),
        "pairs": len(deltas),
    }


@torch.no_grad()
def main():
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )

    actual = lapack_input(ACTUAL_SEED)
    captured = {}

    def capture(matrix, **kwargs):
        captured["low"] = matrix.detach().clone()
        return ORIGINAL(matrix, **kwargs)

    sub.mixed_qr_active = capture
    try:
        sub.custom_kernel(actual)
    finally:
        sub.mixed_qr_active = ORIGINAL
    low = captured["low"]

    stage = paired(
        {
            "production": lambda: ORIGINAL(low, complete=True, module=None),
            "candidate": lambda: active256_t64(
                low, complete=True, module=None
            ),
        },
        24,
    )
    stage_production = ORIGINAL(low, complete=True, module=None)
    stage_candidate = active256_t64(low, complete=True, module=None)
    identity = torch.eye(512, device=low.device)
    stage["max_abs_difference"] = (
        stage_production - stage_candidate
    ).abs().amax().item()
    stage["candidate_orthogonality_max"] = (
        stage_candidate.mT @ stage_candidate - identity
    ).abs().amax().item()

    actual_parent = paired(
        {
            "production": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        },
        24,
    )
    actual_output = parent(actual, True)
    actual_parent["check"] = check_implementation(actual, actual_output)

    rotations = {}
    for seed in ROTATION_SEEDS:
        data = lapack_input(seed)
        timing = paired(
            {
                "production": lambda data=data: parent(data, False),
                "candidate": lambda data=data: parent(data, True),
            },
            8,
        )
        output = parent(data, True)
        timing["check"] = check_implementation(data, output)
        rotations[str(seed)] = timing

    phase_ms = 3.6639
    parent_ms = 32.9165
    required_parent_saving = parent_ms * 0.005
    result = {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "candidate": "compact active256 completion + warp-owned T64",
        "current_hash_profile_ms": {
            "rankdef512_parent": 31.2463,
            "rankdef512_root_split": 11.0816,
            "rankdef512_cqr192_sum": 5.5152,
            "lapack_even512_parent": parent_ms,
            "lapack_even512_root_split": 12.2417,
            "lapack_even512_mixed_qr_active": phase_ms,
            "lapack_even512_child_split": 7.7472,
        },
        "amdahl_budget": {
            "stage_fraction": phase_ms / parent_ms,
            "minimum_stage_fraction": 0.10,
            "required_parent_saving_ms": required_parent_saving,
            "required_stage_speedup_fraction": required_parent_saving / phase_ms,
            "perfect_stage_parent_speedup_fraction": phase_ms / parent_ms,
        },
        "stage_actual": stage,
        "parent_actual": actual_parent,
        "parent_rotations": rotations,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
