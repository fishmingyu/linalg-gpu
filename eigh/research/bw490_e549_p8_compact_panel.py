"""P=8 compact-WY panel prototype for the E549 B32 chase.

The prototype starts from the exact production checkpoint after column 55.
It keeps production's column 56:64 reflector construction as an ordered
producer oracle, then replaces the panel's matrix update by 31 compact local
operators.  Each operator composes eight shifted B32 reflectors and its replay
batches every row/column tile with tensor-core dot products.

This deliberately exposes the remaining implementation question: whether a
two-block-lookahead producer can construct the same reflectors without also
performing the full scalar tile update.  End-to-end timing includes the oracle
producer, while a separate known-reflector timing measures the compact update.

Research only; submission.py is never modified and no auxiliary stream is
created.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
import research.bw489_e549_column_wavefront_feasibility as bw489
from utils import clear_l2_cache


EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
RESULT_PATH = ROOT / "results/bw490_e549_p8_compact_panel.json"
PANEL_LOW = 56
PANEL_HIGH = 63
PANEL_COLUMNS = 8
SPATIAL_BLOCKS = 31
UNION_START = PANEL_HIGH - (PANEL_COLUMNS - 2)  # 57
PAIRS = 24


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def foreign_processes(uuid: str):
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@triton.jit
def _p8_build_operators(reflectors, operators, precision: tl.constexpr):
    batch = tl.program_id(0)
    spatial_block = tl.program_id(1)
    local_row = tl.arange(0, 64)
    # Tensor-core dot requires K>=16.  Pad the rank-8 panel with eight exact
    # zero columns; their triangular coefficients remain zero.
    rank = tl.arange(0, 16)
    active = rank < 8
    column = 63 - rank
    reflector_lane = local_row[:, None] - (7 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, 16):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )
    weighted = tl.dot(
        vectors, tl.trans(triangular), input_precision=precision
    )
    product = tl.dot(
        weighted, tl.trans(vectors), input_precision=precision
    )
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    base = (batch * 31 + spatial_block) * 64 * 64
    tl.store(
        operators + base + operator_row * 64 + operator_col,
        operator,
    )


@triton.jit
def _p8_left_transpose(matrix, operators, precision: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local = tl.arange(0, 64)
    columns = column_tile * 32 + tl.arange(0, 32)
    matrix_base = batch * 1024 * 1024
    operator_row = local[:, None]
    operator_col = local[None, :]
    for reverse_block in tl.range(0, 31):
        spatial_block = 30 - reverse_block
        start = 57 + spatial_block * 32
        rows = start + local
        row_mask = rows < 1024
        operator_base = (batch * 31 + spatial_block) * 64 * 64
        operator = tl.load(
            operators + operator_base + operator_row * 64 + operator_col
        )
        tile = tl.load(
            matrix
            + matrix_base
            + rows[:, None] * 1024
            + columns[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        tile = tl.dot(tl.trans(operator), tile, input_precision=precision)
        tl.store(
            matrix
            + matrix_base
            + rows[:, None] * 1024
            + columns[None, :],
            tile,
            mask=row_mask[:, None],
        )


@triton.jit
def _p8_right(matrix, operators, precision: tl.constexpr):
    batch = tl.program_id(0)
    row_tile = tl.program_id(1)
    rows = row_tile * 32 + tl.arange(0, 32)
    local = tl.arange(0, 64)
    matrix_base = batch * 1024 * 1024
    operator_row = local[:, None]
    operator_col = local[None, :]
    for reverse_block in tl.range(0, 31):
        spatial_block = 30 - reverse_block
        start = 57 + spatial_block * 32
        columns = start + local
        column_mask = columns < 1024
        operator_base = (batch * 31 + spatial_block) * 64 * 64
        operator = tl.load(
            operators + operator_base + operator_row * 64 + operator_col
        )
        tile = tl.load(
            matrix
            + matrix_base
            + rows[:, None] * 1024
            + columns[None, :],
            mask=column_mask[None, :],
            other=0.0,
        )
        tile = tl.dot(tile, operator, input_precision=precision)
        tl.store(
            matrix
            + matrix_base
            + rows[:, None] * 1024
            + columns[None, :],
            tile,
            mask=column_mask[None, :],
        )


@torch.no_grad()
def build_operators(
    reflectors: torch.Tensor, precision: str = "tf32x3"
):
    operators = torch.empty(
        (reflectors.shape[0], SPATIAL_BLOCKS, 64, 64),
        device=reflectors.device,
        dtype=torch.float32,
    )
    _p8_build_operators[(reflectors.shape[0], SPATIAL_BLOCKS)](
        reflectors,
        operators,
        precision=precision,
        num_warps=2,
        num_stages=1,
    )
    return operators


@torch.no_grad()
def compact_update(
    checkpoint: torch.Tensor,
    operators: torch.Tensor,
    precision: str = "tf32x3",
):
    output = checkpoint.clone()
    _p8_left_transpose[(checkpoint.shape[0], 32)](
        output,
        operators,
        precision=precision,
        num_warps=2,
        num_stages=1,
    )
    _p8_right[(checkpoint.shape[0], 32)](
        output,
        operators,
        precision=precision,
        num_warps=2,
        num_stages=1,
    )
    return output


@torch.no_grad()
def production_panel(checkpoint: torch.Tensor):
    output = checkpoint.clone()
    reflectors = torch.zeros(
        (checkpoint.shape[0], 1024, 32, 64),
        device=checkpoint.device,
        dtype=torch.float32,
    )
    bw489.launch_range_(output, PANEL_LOW, PANEL_HIGH + 1, reflectors)
    return output, reflectors


@torch.no_grad()
def oracle_candidate(checkpoint: torch.Tensor, precision: str):
    shadow, reflectors = production_panel(checkpoint)
    operators = build_operators(reflectors, "tf32x3")
    output = compact_update(checkpoint, operators, precision)
    return output, shadow, reflectors, operators


def timed(function):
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


def tensor_difference(left: torch.Tensor, right: torch.Tensor):
    delta = (left - right).abs()
    denominator = torch.linalg.vector_norm(left).clamp_min(1.0e-30)
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(delta.amax().item()),
        "mean_abs": float(delta.mean().item()),
        "relative_frobenius": float(
            (torch.linalg.vector_norm(delta) / denominator).item()
        ),
        "different_elements": int(torch.count_nonzero(left != right).item()),
        "nonfinite": int((~torch.isfinite(right)).sum().item()),
    }


def structural_fill(matrix: torch.Tensor):
    index = torch.arange(1024, device=matrix.device)
    outside = (index[:, None] - index[None, :]).abs() > 32
    values = matrix[:, outside]
    return {
        "outside_band_nonzero": int(torch.count_nonzero(values).item()),
        "outside_band_max_abs": float(values.abs().amax().item()),
        "outside_band_frobenius": float(torch.linalg.vector_norm(values).item()),
    }


@torch.no_grad()
def first64_oracle(matrix: torch.Tensor):
    checkpoint, _ = bw489.run_range(matrix, 0, PANEL_LOW)
    return oracle_candidate(checkpoint, "tf32x3")


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("prototype must use the default CUDA stream")
    properties = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(properties.uuid))
    if outsiders:
        raise RuntimeError(f"assigned GPU is not exclusive: {outsiders}")

    band, counts = bw489.actual_common_band()
    checkpoint, _ = bw489.run_range(band, 0, PANEL_LOW)
    production, reflectors = production_panel(checkpoint)
    operators = build_operators(reflectors, "tf32x3")
    operators_ieee = build_operators(reflectors, "ieee")
    candidates = {
        "tf32x3_builder_tf32x3_replay": compact_update(
            checkpoint, operators, "tf32x3"
        ),
        "ieee_builder_tf32x3_replay": compact_update(
            checkpoint, operators_ieee, "tf32x3"
        ),
        "ieee_builder_ieee_replay": compact_update(
            checkpoint, operators_ieee, "ieee"
        ),
    }
    torch.cuda.synchronize()
    correctness = {
        label: tensor_difference(production, candidate)
        | {
            "candidate_structure": structural_fill(candidate),
            "difference_outside_band": structural_fill(
                candidate - production
            ),
        }
        for label, candidate in candidates.items()
    }
    production_structure = structural_fill(production)
    for candidate in candidates.values():
        del candidate

    q_panel = torch.eye(1024, device=band.device)[None]
    _p8_right[(1, 32)](
        q_panel,
        operators[:1],
        precision="ieee",
        num_warps=2,
        num_stages=1,
    )
    torch.cuda.synchronize()
    index = torch.arange(1024, device=band.device)
    distance = (index[:, None] - index[None, :]).abs()[None]
    nonzero = q_panel != 0.0
    operator_product_structure = {
        "exact_nonzeros": int(torch.count_nonzero(nonzero).item()),
        "exact_bandwidth": int(distance[nonzero].amax().item()),
        "nonzeros_beyond_64": int(
            torch.count_nonzero(nonzero & (distance > 64)).item()
        ),
        "nonzeros_beyond_128": int(
            torch.count_nonzero(nonzero & (distance > 128)).item()
        ),
    }
    del q_panel

    functions = {
        "production_panel": lambda: production_panel(checkpoint),
        "known_reflector_build_and_compact_tf32x3": lambda: compact_update(
            checkpoint, build_operators(reflectors), "tf32x3"
        ),
        "known_reflector_ieee_build_compact_tf32x3": lambda: compact_update(
            checkpoint, build_operators(reflectors, "ieee"), "tf32x3"
        ),
        "known_operator_compact_tf32x3": lambda: compact_update(
            checkpoint, operators, "tf32x3"
        ),
        "known_operator_compact_ieee": lambda: compact_update(
            checkpoint, operators, "ieee"
        ),
        "oracle_end_to_end_tf32x3": lambda: oracle_candidate(
            checkpoint, "tf32x3"
        ),
        "first64_production": lambda: bw489.run_range(band, 0, 64),
        "first64_oracle": lambda: first64_oracle(band),
    }
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    names = tuple(functions)
    for pair in range(PAIRS):
        shift = pair % len(names)
        order = names[shift:] + names[:shift]
        for name in order:
            samples[name].append(timed(functions[name]))
        print(f"pair={pair + 1:02d}/{PAIRS}", flush=True)
    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }

    production_ms = medians["production_panel"]
    known_build_ms = medians["known_reflector_build_and_compact_tf32x3"]
    oracle_ms = medians["oracle_end_to_end_tf32x3"]
    known_operator_ms = medians["known_operator_compact_tf32x3"]
    first64_production_ms = medians["first64_production"]
    first64_oracle_ms = medians["first64_oracle"]
    result = {
        "experiment": "BW490_E549_p8_compact_panel",
        "decision": "NO_GO_P8_SPATIAL_COMPACT_WY",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": properties.name,
            "uuid": str(properties.uuid),
            "default_stream_verified": True,
        },
        "actual_counts": counts,
        "segment": {
            "checkpoint_columns": [0, PANEL_LOW],
            "panel_columns": [PANEL_LOW, PANEL_HIGH + 1],
            "p": PANEL_COLUMNS,
            "spatial_operators": SPATIAL_BLOCKS,
            "operator_shape": [64, 64],
            "combined_far_tiles": SPATIAL_BLOCKS,
        },
        "correctness_vs_production_panel": correctness,
        "production_panel_structure": production_structure,
        "panel_operator_product_structure": operator_product_structure,
        "samples_ms": samples,
        "medians_ms": medians,
        "gates": {
            "required_segment_saving_fraction": 0.10,
            "known_reflector_compact_saving_fraction": (
                1.0 - known_build_ms / production_ms
            ),
            "known_operator_compact_saving_fraction": (
                1.0 - known_operator_ms / production_ms
            ),
            "oracle_end_to_end_saving_fraction": 1.0 - oracle_ms / production_ms,
            "first64_oracle_saving_fraction": (
                1.0 - first64_oracle_ms / first64_production_ms
            ),
            "required_full_chase_projection_ms": 3.0,
        },
        "interpretation": {
            "association": (
                "Eight same-spatial-block reflectors are composed in reverse "
                "column order; spatial operators replay in reverse order for "
                "Q_panel^T A Q_panel"
            ),
            "producer_oracle": (
                "Production panel execution supplies dependency-correct "
                "reflectors. This duplicates matrix updates and is not a "
                "promotable implementation."
            ),
            "remaining_work": (
                "A viable candidate must replace the oracle with a two-block "
                "lookahead producer that updates only construction-critical "
                "entries before compact replay."
            ),
            "measured_failure": (
                "Even with prebuilt operators, two-sided compact replay is "
                "slower than the entire production panel. Grouping eight "
                "columns by spatial block creates a wide intermediate panel "
                "operator, so dense replay work dominates; IEEE T construction "
                "does not reduce the association error."
            ),
        },
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
