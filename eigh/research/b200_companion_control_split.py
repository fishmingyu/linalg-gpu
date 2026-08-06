"""Split duplicated n1024 compact-WY control work from row-tile apply work.

Production launches ``_compact_companion_kernel`` over ``(batch, 16)``.  Every
tile_m program computes the identical H=V.T@P and C=T@H@T.T before applying C
to its own 64 rows.  This research candidate computes C once per batch into a
32x32 scratch tensor, then launches the 16 row-tile apply programs.  Dot
precision, loop order, row application, and the following symmetric update are
unchanged.  The only structural cost is one extra kernel launch per panel.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation
import research.b200_band32_dsm_pipeline as bench
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "8031200ee20e5b190c7d410ff8ac960ce5727705513257a1131e5474b4517a1e"
RESULT_PATH = ROOT / "results/b200_companion_control_split.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STABILITY_TRIALS = 12
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_BLOCK_UPDATE = sub._compact_block_update


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


@triton.jit
def _control_once_kernel(
    product,
    panel,
    triangular,
    control,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    rank = tl.arange(0, 32)
    h = tl.zeros((32, 32), tl.float32)
    for current_k in tl.range(0, panel_rows, block_k):
        inner = current_k + tl.arange(0, block_k)
        v = tl.load(
            panel
            + batch * panel_rows * 32
            + inner[None, :]
            + rank[:, None] * panel_rows,
            mask=inner[None, :] < panel_rows,
            other=0.0,
        )
        p = tl.load(
            product
            + batch * n * 32
            + (active_start + inner[:, None]) * 32
            + rank[None, :],
            mask=inner[:, None] < panel_rows,
            other=0.0,
        )
        h += tl.dot(v, p, input_precision="ieee")

    t = tl.load(
        triangular
        + batch * 32 * 32
        + rank[:, None] * 32
        + rank[None, :]
    )
    correction = tl.dot(t, h, input_precision="ieee")
    correction = tl.dot(correction, tl.trans(t), input_precision="ieee")
    tl.store(
        control
        + batch * 32 * 32
        + rank[:, None] * 32
        + rank[None, :],
        correction,
    )


@triton.jit
def _companion_apply_exact_kernel(
    product,
    panel,
    triangular,
    control,
    output,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block_m: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    rows = tile_m * block_m + tl.arange(0, block_m)
    rank = tl.arange(0, 32)
    correction = tl.load(
        control
        + batch * 32 * 32
        + rank[:, None] * 32
        + rank[None, :]
    )
    t = tl.load(
        triangular
        + batch * 32 * 32
        + rank[:, None] * 32
        + rank[None, :]
    )
    p_rows = tl.load(
        product + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=rows[:, None] < n,
        other=0.0,
    )
    y = tl.dot(p_rows, tl.trans(t), input_precision="ieee")
    local_rows = rows - active_start
    v_rows = tl.load(
        panel
        + batch * panel_rows * 32
        + local_rows[:, None]
        + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0)
        & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    companion = y - 0.5 * tl.dot(
        v_rows, correction, input_precision="ieee"
    )
    tl.store(
        output + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        companion,
        mask=rows[:, None] < n,
    )


@torch.no_grad()
def candidate_block_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    triangular: torch.Tensor,
    *,
    active_start: int,
    precision: str,
) -> torch.Tensor:
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, sub.BLOCK), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, tiles)](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=3,
    )
    control = torch.empty(
        (batch, 32, 32), device=matrix.device, dtype=torch.float32
    )
    _control_once_kernel[(batch,)](
        product,
        panel,
        triangular,
        control,
        n,
        active_start,
        panel_rows,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    companion = torch.empty_like(product)
    _companion_apply_exact_kernel[(batch, tiles)](
        product,
        panel,
        triangular,
        control,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        num_warps=8,
        num_stages=2,
    )
    output = torch.empty_like(matrix)
    sub._compact_symmetric_update_kernel[(batch, tiles, tiles)](
        matrix,
        panel,
        companion,
        output,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=2,
    )
    return output


@contextlib.contextmanager
def patched(enabled: bool):
    sub._compact_block_update = (
        candidate_block_update if enabled else ORIGINAL_BLOCK_UPDATE
    )
    try:
        yield
    finally:
        sub._compact_block_update = ORIGINAL_BLOCK_UPDATE


@torch.no_grad()
def reduce_dense(dense: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.dense_to_band32(
            dense, precision="tf32", save_panels=True
        )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def equality(production, candidate):
    panels_equal = len(production[1]) == len(candidate[1])
    if panels_equal:
        panels_equal = all(
            pa[0] == pb[0]
            and torch.equal(pa[1], pb[1])
            and torch.equal(pa[2], pb[2])
            for pa, pb in zip(production[1], candidate[1])
        )
    return {
        "reduced_bitwise_equal": bool(torch.equal(production[0], candidate[0])),
        "reduced_max_abs": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "panels_bitwise_equal": bool(panels_equal),
    }


@torch.no_grad()
def parent_checks(data: torch.Tensor):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return result


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = bench.foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    actual = bench.matrix_for(DECLARED_SEED)
    exact = actual[bench.exact_mask(actual)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    result = {
        "experiment": "B200_companion_control_split",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "actual_counts": {
            "exact": int(exact.shape[0]),
            "dense_to_band": int(dense.shape[0]),
            "native_band": int(native.sum().item()),
            "tiles_per_n1024_panel": 16,
            "panels": 31,
        },
        "candidate": {
            "control_grid": "(batch,) once per panel",
            "apply_grid": "(batch,16) once per panel",
            "scratch": "batch x 32 x 32 FP32",
            "removed_control_recomputations": "15/16 per batch/panel",
            "extra_launches": "one per panel (31 total)",
            "auxiliary_streams": False,
        },
        "stage_stability": [],
        "stage_timing": None,
        "actual_checks": None,
        "parent_timing": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    reference = reduce_dense(dense, False)
    for trial in range(STABILITY_TRIALS):
        candidate = reduce_dense(dense, True)
        torch.cuda.synchronize()
        row = {"trial": trial, **equality(reference, candidate)}
        result["stage_stability"].append(row)
        print(f"stability {trial + 1:02d}/{STABILITY_TRIALS} {row}", flush=True)
        del candidate
    del reference
    bitwise = all(
        row["reduced_bitwise_equal"] and row["panels_bitwise_equal"]
        for row in result["stage_stability"]
    )
    if bitwise:
        result["stage_timing"] = bench.strict_pairs(
            lambda: reduce_dense(dense, False),
            lambda: reduce_dense(dense, True),
            STAGE_PAIRS,
            "dense20",
        )
        result["actual_checks"] = parent_checks(actual)
        result["parent_timing"] = bench.strict_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
        for global_seed in ROTATIONS:
            declared = _combine(DECLARED_SEED, global_seed)
            data = bench.matrix_for(declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                "checks": parent_checks(data),
            }
            result["rotations"].append(row)
            print(f"rotation={global_seed} checks={row['checks']}", flush=True)
            del data
            assert_hash(f"rotation_{global_seed}")
            RESULT_PATH.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n"
            )

    actual_ok = bool(
        result["actual_checks"] is not None
        and result["actual_checks"]["candidate"][0]
    )
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(row["checks"]["candidate"][0] for row in result["rotations"])
    )
    parent_gate = bool(
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_reduction_fraction"] >= 0.005
        and result["parent_timing"]["candidate_faster_pairs"] >= 24
    )
    result["gate"] = {
        "dense20_and_panels_bitwise_12_of_12": bitwise,
        "actual_checker": actual_ok,
        "four_rotations_checker": rotations_ok,
        "parent_at_least_half_percent_and_24_of_32_wins": parent_gate,
        "passed": bitwise and actual_ok and rotations_ok and parent_gate,
    }
    result["decision"] = (
        "RESEARCH_PROMOTION_CANDIDATE"
        if result["gate"]["passed"]
        else "REJECT_OR_KEEP_RESEARCH_ONLY"
    )
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
