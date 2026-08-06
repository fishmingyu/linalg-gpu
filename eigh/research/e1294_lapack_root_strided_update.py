"""E1294: fuse the first active256 trailing copy/cast/GEMM into Triton."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "728c41c1daeea344677e8e7ecccfd9d183609b23b9a84500111d7c9c4d458d57"
OUTPUT = ROOT / "results/e1294_lapack_root_strided_update.json"
ORIGINAL = sub._lapack_active256_complete
CONFIGS = {
    "m64n64w8s2": (64, 64, 8, 2),
    "m64n32w4s2": (64, 32, 4, 2),
    "m32n64w4s2": (32, 64, 4, 2),
    "m32n32w4s2": (32, 32, 4, 2),
}


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def _strided_panel_update(
    source,
    panel,
    transformed,
    output,
    source_batch_stride,
    source_row_stride,
    source_column_stride,
    panel_batch_stride,
    panel_row_stride,
    panel_column_stride,
    transformed_batch_stride,
    transformed_row_stride,
    transformed_column_stride,
    output_batch_stride,
    output_row_stride,
    output_column_stride,
    rows: tl.constexpr,
    columns: tl.constexpr,
    inner: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    rows_index = tl.program_id(1) * block_m + tl.arange(0, block_m)
    columns_index = tl.program_id(2) * block_n + tl.arange(0, block_n)
    accumulator = tl.zeros((block_m, block_n), tl.float32)
    for begin in tl.static_range(0, inner, block_k):
        rank = begin + tl.arange(0, block_k)
        left = tl.load(
            panel
            + batch * panel_batch_stride
            + rows_index[:, None] * panel_row_stride
            + rank[None, :] * panel_column_stride,
            mask=(rows_index[:, None] < rows) & (rank[None, :] < inner),
            other=0.0,
        )
        right = tl.load(
            transformed
            + batch * transformed_batch_stride
            + rank[:, None] * transformed_row_stride
            + columns_index[None, :] * transformed_column_stride,
            mask=(rank[:, None] < inner) & (columns_index[None, :] < columns),
            other=0.0,
        ).to(tl.float16)
        accumulator += tl.dot(left, right)
    mask = (rows_index[:, None] < rows) & (columns_index[None, :] < columns)
    old = tl.load(
        source
        + batch * source_batch_stride
        + rows_index[:, None] * source_row_stride
        + columns_index[None, :] * source_column_stride,
        mask=mask,
        other=0.0,
    )
    tl.store(
        output
        + batch * output_batch_stride
        + rows_index[:, None] * output_row_stride
        + columns_index[None, :] * output_column_stride,
        old - accumulator,
        mask=mask,
    )


def fused_update(source, panel, transformed, output, config):
    rows, columns = source.shape[-2:]
    inner = panel.shape[-1]
    block_m, block_n, warps, stages = config
    _strided_panel_update[
        (source.shape[0], triton.cdiv(rows, block_m), triton.cdiv(columns, block_n))
    ](
        source,
        panel,
        transformed,
        output,
        source.stride(0),
        source.stride(1),
        source.stride(2),
        panel.stride(0),
        panel.stride(1),
        panel.stride(2),
        transformed.stride(0),
        transformed.stride(1),
        transformed.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        rows=rows,
        columns=columns,
        inner=inner,
        block_m=block_m,
        block_n=block_n,
        block_k=32,
        num_warps=warps,
        num_stages=stages,
    )


@torch.no_grad()
def candidate(matrix: torch.Tensor, config) -> torch.Tensor:
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError("LAPACK active completion expects contiguous 512x256")
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = sub._lapack_active256_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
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
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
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
                if offset == 0:
                    fused_update(
                        trailing_input, v16, transformed, trailing_output, config
                    )
                else:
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
                active_q = q[:, offset:, offset:]
                transformed = (
                    triangular.mT @ v32.mT
                    if first_replay
                    else triangular.mT @ (v32.mT @ active_q)
                )
            else:
                active_q = q
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )
            first_replay = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(config):
    sub._lapack_active256_complete = lambda matrix: candidate(matrix, config)
    try:
        yield
    finally:
        sub._lapack_active256_complete = ORIGINAL


@torch.no_grad()
def parent(data, config):
    if config is None:
        return sub.custom_kernel(data)
    with patched(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture(data):
    values = []

    def wrapper(value):
        if not values:
            values.append(value.detach().clone())
        return ORIGINAL(value)

    sub._lapack_active256_complete = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._lapack_active256_complete = ORIGINAL
    if len(values) != 1:
        raise RuntimeError(f"capture count {len(values)}")
    return values[0]


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    stage_input = capture(data)
    baseline = ORIGINAL(stage_input)
    variants = {}
    for label, config in CONFIGS.items():
        trial = candidate(stage_input, config)
        variants[label] = {
            "config": list(config),
            "max_abs": float((baseline - trial).abs().amax()),
            "orthogonality_max": float(
                (
                    trial.mT @ trial
                    - torch.eye(512, device=trial.device)[None]
                ).abs().amax()
            ),
            "stage_timing": paired(
                lambda: ORIGINAL(stage_input),
                lambda config=config: candidate(stage_input, config),
                24,
            ),
        }
    selected = max(
        variants,
        key=lambda label: variants[label]["stage_timing"][
            "paired_saving_median_ms"
        ],
    )
    selected_config = CONFIGS[selected]
    parent_checker = None
    parent_timing = None
    if (
        variants[selected]["stage_timing"]["paired_saving_median_ms"] >= 0.06
        and variants[selected]["max_abs"] <= 5.0e-4
    ):
        output = parent(data, selected_config)
        parent_checker = list(check_implementation(data, output))
        if parent_checker[0]:
            parent_timing = paired(
                lambda: parent(data, None),
                lambda: parent(data, selected_config),
                32,
            )
    decision = (
        "PROMOTE_TO_ROTATIONS"
        if parent_timing is not None
        and parent_timing["paired_saving_median_ms"] >= 0.05
        else "NO_GO_PARENT"
    )
    result = {
        "experiment": "E1294 LAPACK root first strided trailing update",
        "submission_sha256": EXPECTED,
        "stage_shape": list(stage_input.shape),
        "variants": variants,
        "selected": selected,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": decision,
        "kill_criterion": "stage saving >=0.06 ms, parent saving >=0.05 ms",
        "submission_modified": False,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
