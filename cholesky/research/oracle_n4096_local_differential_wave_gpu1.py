"""Short-K Cholesky-differential replacement for n=4096 sparse wave five.

Research only.  Production has four full packed-FP16 Jacobi waves, then a
sparse fifth wave whose history work is 76.1% of a full lower Gram, followed
by the existing sparse bridge.  Given adjacent packed states L3 and L4, the
fourth-wave residual can be recovered elementwise from Delta=L4-L3:

    R3_ij = Delta_ij * diag(L3)_j / gain4_j.

The next exact residual obeys

    R4 = R3 - L4 @ Delta.T - Delta @ L3.T.

This oracle truncates only the two differential products to a recent K
window.  It therefore tests a genuinely different kernel structure: two
short-K products in place of the fifth wave's full left-history Gram.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (
    "/home/zhongmingy/repos/reference-kernels/problems/"
    "linalg/cholesky_py/reference.py"
)
spec = importlib.util.spec_from_file_location("reference", REFERENCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load official reference")
reference = importlib.util.module_from_spec(spec)
sys.modules["reference"] = reference
spec.loader.exec_module(reference)

sys.path.insert(0, str(ROOT / "research"))
import oracle_n4096_fourfull_sparse_fifth_gpu1 as base


def sparse_tiles() -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int], ...],
]:
    tail = tuple(
        (row, column)
        for row in range(base.BLOCKS)
        for column in range(row + 1)
        if column >= 10
    )

    def uniform(column: int, count: int):
        span = base.BLOCKS - column
        return tuple(
            (
                column
                + (
                    index * (span - 1) + (count - 2) // 2
                )
                // (count - 1),
                column,
            )
            for index in range(count)
        )

    # The output fifth wave has two sampled columns in addition to tail10.
    # The bridge's authoritative packed history deliberately uses tail10.
    return tail + uniform(9, 12) + uniform(8, 8), tail


def coordinates(iteration: int, device):
    x, quadratic, cubic = base.coordinates(device)
    gain = (
        base.WAVE_BASE[iteration]
        + base.WAVE_SLOPE[iteration] * x
        + base.WAVE_CURVE[iteration] * quadratic
        + base.WAVE_CUBIC[iteration] * cubic
    )
    diagonal_gain = torch.clamp(
        base.DIAGONAL_BASE[iteration]
        + base.DIAGONAL_SLOPE[iteration] * x
        + base.DIAGONAL_CURVE[iteration] * quadratic
        + base.DIAGONAL_CUBIC[iteration] * cubic,
        -1.0,
        1.4,
    )
    return gain, diagonal_gain


def prefix_pair(data: torch.Tensor):
    current = base.initialize(data).to(torch.float16).float()
    for iteration in range(3):
        current = base.wave(data, current, iteration).to(
            torch.float16
        ).float()
    previous = current
    current = base.wave(data, previous, 3).to(torch.float16).float()
    return previous, current


def differential_fifth(
    previous: torch.Tensor,
    current: torch.Tensor,
    *,
    window: int,
    scale: float,
    diagonal_scale: float,
    mode: str,
    history_beta: float,
    sample_stride: int,
    sample_offset: int,
    recent_blocks: int,
):
    """Approximate production wave five using two recent-history products."""
    gain4, diagonal_gain4 = coordinates(3, current.device)
    gain5, diagonal_gain5 = coordinates(4, current.device)
    delta = current - previous
    previous_diagonal = previous.diagonal(dim1=-2, dim2=-1)
    current_diagonal = current.diagonal(dim1=-2, dim2=-1)
    recovered = (
        delta
        * previous_diagonal[:, None, :]
        / gain4.clamp_min(0.05)[None, None, :]
    )
    recovered_diagonal = (
        current_diagonal.square() - previous_diagonal.square()
    ) / torch.where(
        diagonal_gain4.abs() > 0.01,
        diagonal_gain4,
        torch.copysign(
            torch.full_like(diagonal_gain4, 0.01),
            diagonal_gain4,
        ),
    )[None, :]

    updated = current.clone()
    output_tiles, _ = sparse_tiles()
    selected_by_column: dict[int, list[int]] = {}
    for row, column in output_tiles:
        selected_by_column.setdefault(column, []).append(row)

    for column_block, selected_rows in selected_by_column.items():
        begin = column_block * base.BLOCK
        end = begin + base.BLOCK
        k_begin = max(0, end - window)
        rows_begin = min(selected_rows) * base.BLOCK
        rows_end = (max(selected_rows) + 1) * base.BLOCK
        if sample_stride:
            sampled_current = []
            sampled_delta_rows = []
            sampled_delta_columns = []
            sampled_previous = []
            recent_start = max(
                0, column_block + 1 - recent_blocks
            )
            for k_block in range(column_block + 1):
                recent = k_block >= recent_start
                sampled = (
                    k_block % sample_stride == sample_offset
                )
                if not (recent or sampled):
                    continue
                weight = 1.0 if recent else float(sample_stride)
                k0 = k_block * base.BLOCK
                k1 = k0 + base.BLOCK
                sampled_current.append(
                    current[:, rows_begin:rows_end, k0:k1] * weight
                )
                sampled_delta_rows.append(
                    delta[:, rows_begin:rows_end, k0:k1] * weight
                )
                sampled_delta_columns.append(
                    delta[:, begin:end, k0:k1]
                )
                sampled_previous.append(
                    previous[:, begin:end, k0:k1]
                )
            left_correction = torch.bmm(
                torch.cat(sampled_current, dim=-1),
                torch.cat(sampled_delta_columns, dim=-1).mT,
            )
            right_correction = torch.bmm(
                torch.cat(sampled_delta_rows, dim=-1),
                torch.cat(sampled_previous, dim=-1).mT,
            )
        else:
            left_correction = torch.bmm(
                current[:, rows_begin:rows_end, k_begin:end],
                delta[:, begin:end, k_begin:end].mT,
            )
            right_correction = torch.bmm(
                delta[:, rows_begin:rows_end, k_begin:end],
                previous[:, begin:end, k_begin:end].mT,
            )
        if mode == "both":
            correction = left_correction + right_correction
        elif mode == "right":
            correction = right_correction
        elif mode == "left":
            correction = left_correction
        elif mode == "right_diag":
            # For i>=j, the k=j atom of L4 @ Delta.T is inexpensive and
            # captures the diagonal-motion part omitted by the one-sided
            # differential product.
            correction = right_correction + (
                current[:, rows_begin:rows_end, begin:end]
                * delta.diagonal(dim1=-2, dim2=-1)[
                    :, None, begin:end
                ]
            )
        else:
            raise ValueError(mode)
        # Control-variate extrapolation for the omitted old prefix.  beta=0
        # is the exact recent window; beta=1 treats differential energy as
        # uniform over K and scales it by full_prefix/recent_window.
        if not sample_stride:
            represented = end - k_begin
            prefix_ratio = (
                end / represented if represented > 0 else 1.0
            )
            correction.mul_(
                1.0 + history_beta * (prefix_ratio - 1.0)
            )
        residual = (
            recovered[:, rows_begin:rows_end, begin:end] - correction
        )
        for row_block in selected_rows:
            row0 = row_block * base.BLOCK
            row1 = row0 + base.BLOCK
            local0 = row0 - rows_begin
            local1 = row1 - rows_begin
            proposal = (
                current[:, row0:row1, begin:end]
                + scale
                * gain5[None, None, begin:end]
                * residual[:, local0:local1]
                / current_diagonal[:, None, begin:end]
            )
            if row_block == column_block:
                proposal = torch.tril(proposal)
                local_diagonal = torch.arange(
                    base.BLOCK, device=current.device
                )
                r4_diagonal = recovered_diagonal[:, begin:end] - correction[
                    :, local_diagonal, local_diagonal
                ]
                proposal.diagonal(dim1=-2, dim2=-1).copy_(
                    torch.sqrt(
                        torch.clamp_min(
                            current_diagonal[:, begin:end].square()
                            + diagonal_scale
                            * diagonal_gain5[None, begin:end]
                            * r4_diagonal,
                            torch.finfo(torch.float32).tiny,
                        )
                    )
                )
            updated[:, row0:row1, begin:end] = proposal
    return updated


def score(data: torch.Tensor, factor: torch.Tensor) -> float:
    return float(base.scores(data, factor)[0].max())


def theoretical_work(window: int):
    output_tiles, _ = sparse_tiles()
    full_tiles = tuple(
        (row, column)
        for row in range(base.BLOCKS)
        for column in range(row + 1)
    )
    production_fifth = base.work(output_tiles)
    # base.work counts K64 dot iterations.  The differential has two
    # products, so it consumes two dot iterations for every retained K64.
    differential = sum(
        2 * min(window // 64, 2 * (column + 1))
        for _, column in output_tiles
    )
    return production_fifth, differential, base.work(full_tiles)


def theoretical_mode_work(window: int, mode: str):
    production, both, full = theoretical_work(window)
    if mode == "both":
        candidate = both
    else:
        candidate = both // 2
    return production, candidate, full


def theoretical_sample_work(
    stride: int,
    offset: int,
    recent_blocks: int,
    mode: str,
):
    output_tiles, _ = sparse_tiles()
    full_tiles = tuple(
        (row, column)
        for row in range(base.BLOCKS)
        for column in range(row + 1)
    )
    production = base.work(output_tiles)
    candidate = 0
    products = 2 if mode == "both" else 1
    for _, column in output_tiles:
        recent_start = max(0, column + 1 - recent_blocks)
        selected = sum(
            k >= recent_start or k % stride == offset
            for k in range(column + 1)
        )
        candidate += products * 2 * selected
    return production, candidate, base.work(full_tiles)


def make_data(seeds: tuple[int, ...], batch: int):
    return torch.cat(
        tuple(
            reference.generate_input(
                batch, base.N, 2, seed, case="dense"
            )
            for seed in seeds
        ),
        dim=0,
    )


def evaluate(
    data: torch.Tensor,
    windows: tuple[int, ...],
    scales: tuple[float, ...],
    diagonal_scales: tuple[float, ...],
    modes: tuple[str, ...],
    history_betas: tuple[float, ...],
    sample_strides: tuple[int, ...],
    sample_offsets: tuple[int, ...],
    recent_block_options: tuple[int, ...],
):
    previous, current = prefix_pair(data)
    exact = base.wave(data, current, 4)
    exact_packed = exact.to(torch.float16).float()
    output_tiles, history_tiles = sparse_tiles()
    exact_hybrid_packed = base.select_tiles(
        current, exact_packed, history_tiles
    )
    exact_hybrid_output = base.select_tiles(
        current, exact, output_tiles
    )
    exact_final = base.bridge(
        data,
        exact_hybrid_packed,
        base_output=exact_hybrid_output,
    )
    print(
        "BASE",
        "four",
        score(data, current),
        "production_math",
        score(data, exact_final),
        flush=True,
    )
    records = []
    samplers = [(0, 0, 0)]
    samplers.extend(
        (stride, offset, recent)
        for stride in sample_strides
        for offset in sample_offsets
        if offset < stride
        for recent in recent_block_options
    )
    for window in windows:
        for mode in modes:
            for sample_stride, sample_offset, recent_blocks in samplers:
                if sample_stride:
                    fifth_work, candidate_work, full_work = (
                        theoretical_sample_work(
                            sample_stride,
                            sample_offset,
                            recent_blocks,
                            mode,
                        )
                    )
                else:
                    fifth_work, candidate_work, full_work = (
                        theoretical_mode_work(window, mode)
                    )
                for scale in scales:
                    for diagonal_scale in diagonal_scales:
                        for history_beta in history_betas:
                            candidate = differential_fifth(
                                previous,
                                current,
                                window=window,
                                scale=scale,
                                diagonal_scale=diagonal_scale,
                                mode=mode,
                                history_beta=history_beta,
                                sample_stride=sample_stride,
                                sample_offset=sample_offset,
                                recent_blocks=recent_blocks,
                            )
                            candidate_packed = candidate.to(
                                torch.float16
                            ).float()
                            hybrid_packed = base.select_tiles(
                                current,
                                candidate_packed,
                                history_tiles,
                            )
                            hybrid_output = base.select_tiles(
                                current, candidate, output_tiles
                            )
                            output = base.bridge(
                                data,
                                hybrid_packed,
                                base_output=hybrid_output,
                            )
                            value = score(data, output)
                            record = (
                                value,
                                window,
                                mode,
                                scale,
                                diagonal_scale,
                                history_beta,
                                sample_stride,
                                sample_offset,
                                recent_blocks,
                                candidate_work / fifth_work,
                                (
                                    fifth_work - candidate_work
                                ) / full_work,
                            )
                            records.append(record)
                            print(
                                "CANDIDATE", record, flush=True
                            )
                            del candidate, candidate_packed
                            del hybrid_packed, hybrid_output, output
    print("BEST", *sorted(records)[:24], sep="\n", flush=True)
    return sorted(records)


def parse_csv(text: str, cast):
    return tuple(cast(item) for item in text.split(",") if item)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seeds", default="48096")
    parser.add_argument("--windows", default="128,256,384,512,768,1024")
    parser.add_argument(
        "--scales", default="0.65,0.75,0.85,0.95,1.05"
    )
    parser.add_argument(
        "--diagonal-scales", default="0.0,0.5,0.75,1.0"
    )
    parser.add_argument(
        "--modes", default="both,right,right_diag,left"
    )
    parser.add_argument(
        "--history-betas", default="0.0"
    )
    parser.add_argument("--sample-strides", default="")
    parser.add_argument("--sample-offsets", default="0")
    parser.add_argument("--recent-blocks", default="0")
    args = parser.parse_args()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.inference_mode():
            data = make_data(
                parse_csv(args.seeds, int), args.batch
            )
            evaluate(
                data,
                parse_csv(args.windows, int),
                parse_csv(args.scales, float),
                parse_csv(args.diagonal_scales, float),
                parse_csv(args.modes, str),
                parse_csv(args.history_betas, float),
                parse_csv(args.sample_strides, int),
                parse_csv(args.sample_offsets, int),
                parse_csv(args.recent_blocks, int),
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


if __name__ == "__main__":
    main()
