#!/usr/bin/env python3
"""Reopen n=4096 sparse-wave deletion with fixed-scale FP8 products.

The earlier active-tail audit priced the exact adjacent-state identity as two
TF32 products and therefore found no arithmetic win.  A late Jacobi delta has
a stable, much smaller range than the factor.  This oracle quantizes the two
operands with independent fixed E4M3 scales, eliminating block-scale
reductions while retaining the exact recovered previous-wave residual.
"""

from __future__ import annotations

import argparse
import json

import torch

from reference import generate_input
import oracle_n4096_fourfull_sparse_fifth_gpu1 as base
import oracle_n4096_local_differential_wave_gpu1 as delta_base


def q8_fixed(value: torch.Tensor, inverse_scale: float) -> torch.Tensor:
    normalized = torch.clamp(
        value * inverse_scale,
        -448.0,
        448.0,
    )
    return (
        normalized.to(torch.float8_e4m3fn).to(torch.float32)
        / inverse_scale
    )


def q8_grouped(value: torch.Tensor, group: int) -> torch.Tensor:
    grouped = value.reshape(
        *value.shape[:-1],
        value.shape[-1] // group,
        group,
    )
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    scale = maximum / 448.0
    scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    quantized = torch.clamp(grouped / scale, -448.0, 448.0)
    return (
        quantized.to(torch.float8_e4m3fn).to(torch.float32) * scale
    ).reshape_as(value)


def quantize(
    value: torch.Tensor,
    quantizer: str,
    inverse_scale: float,
) -> torch.Tensor:
    if quantizer.startswith("pmf"):
        return q8_fixed(value, inverse_scale)
    if quantizer.startswith("midconcatf"):
        return q8_fixed(value, inverse_scale)
    if quantizer.startswith("concatf"):
        return q8_fixed(value, inverse_scale)
    if quantizer.startswith("concat"):
        group = int(quantizer.removeprefix("concat").split("a", 1)[0])
        return q8_grouped(value, group)
    if quantizer == "fixed":
        return q8_fixed(value, inverse_scale)
    if quantizer == "row":
        return q8_grouped(value, value.shape[-1])
    if quantizer.startswith("block"):
        return q8_grouped(value, int(quantizer.removeprefix("block")))
    raise ValueError(quantizer)


def midpoint_concat_group(quantizer: str) -> int | None:
    if not quantizer.startswith("midconcatf"):
        return None
    return int(quantizer.removeprefix("midconcatf"))


def plus_minus_configuration(
    quantizer: str,
) -> tuple[float, float] | None:
    if not quantizer.startswith("pmf"):
        return None
    alpha_encoded, scale_encoded = (
        quantizer.removeprefix("pmf").split("s", 1)
    )
    return float(alpha_encoded), float(scale_encoded)


def concat_configuration(
    quantizer: str,
) -> tuple[int, float, float | None, float | None] | None:
    if quantizer.startswith("concatf"):
        encoded = quantizer.removeprefix("concatf")
        group_encoded, remainder = encoded.split("a", 1)
        alpha_encoded, remainder = remainder.split("l", 1)
        left_encoded, right_encoded = remainder.split("r", 1)
        return (
            int(group_encoded),
            float(alpha_encoded),
            float(left_encoded),
            float(right_encoded),
        )
    if not quantizer.startswith("concat"):
        return None
    encoded = quantizer.removeprefix("concat")
    group_encoded, alpha_encoded = encoded.split("a", 1)
    return int(group_encoded), float(alpha_encoded), None, None


def concatenated_midpoint_correction(
    quantized_midpoint: torch.Tensor,
    quantized_delta: torch.Tensor,
    *,
    rows_begin: int,
    rows_end: int,
    columns_begin: int,
    columns_end: int,
    group: int,
) -> torch.Tensor:
    if columns_end % group:
        raise RuntimeError("midpoint concatenation group does not divide K")
    left = torch.cat(
        (
            quantized_midpoint[:, rows_begin:rows_end, :columns_end],
            quantized_delta[:, rows_begin:rows_end, :columns_end],
        ),
        dim=-1,
    )
    right = torch.cat(
        (
            quantized_delta[
                :, columns_begin:columns_end, :columns_end
            ],
            quantized_midpoint[
                :, columns_begin:columns_end, :columns_end
            ],
        ),
        dim=-1,
    )
    return torch.bmm(left, right.mT)


def concatenated_asymmetric_correction(
    previous: torch.Tensor,
    current: torch.Tensor,
    state_delta: torch.Tensor,
    *,
    rows_begin: int,
    rows_end: int,
    columns_begin: int,
    columns_end: int,
    group: int,
    alpha: float,
    left_inverse_scale: float | None,
    right_inverse_scale: float | None,
) -> torch.Tensor:
    correction = None
    for history_begin in range(0, columns_end, group):
        history_end = history_begin + group
        left = torch.cat(
            (
                current[
                    :, rows_begin:rows_end, history_begin:history_end
                ],
                alpha
                * state_delta[
                    :, rows_begin:rows_end, history_begin:history_end
                ],
            ),
            dim=-1,
        )
        right = torch.cat(
            (
                state_delta[
                    :,
                    columns_begin:columns_end,
                    history_begin:history_end,
                ],
                previous[
                    :,
                    columns_begin:columns_end,
                    history_begin:history_end,
                ]
                / alpha,
            ),
            dim=-1,
        )
        if left_inverse_scale is None:
            left = q8_grouped(left, 2 * group)
            right = q8_grouped(right, 2 * group)
        else:
            if right_inverse_scale is None:
                raise RuntimeError("missing right inverse scale")
            left = q8_fixed(left, left_inverse_scale)
            right = q8_fixed(right, right_inverse_scale)
        product = torch.bmm(left, right.mT)
        correction = (
            product if correction is None else correction + product
        )
    if correction is None:
        raise RuntimeError("empty correction")
    return correction


def relative_rmse(reference: torch.Tensor, value: torch.Tensor) -> float:
    return float(
        torch.sqrt(
            torch.mean((reference - value) ** 2)
            / torch.mean(reference**2)
        )
    )


def quantized_fifth(
    previous: torch.Tensor,
    current: torch.Tensor,
    *,
    state_inverse_scale: float,
    delta_inverse_scale: float,
    update_scale: float,
    diagonal_scale: float,
    symmetric_midpoint: bool,
    quantizer: str,
    repair_columns: tuple[int, ...],
    repair_window: int,
    gain_columns: tuple[int, ...],
    gain_multiplier: float,
) -> torch.Tensor:
    gain4, diagonal_gain4 = delta_base.coordinates(3, current.device)
    gain5, diagonal_gain5 = delta_base.coordinates(4, current.device)
    state_delta = current - previous
    previous_diagonal = previous.diagonal(dim1=-2, dim2=-1)
    current_diagonal = current.diagonal(dim1=-2, dim2=-1)
    recovered = (
        state_delta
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

    midpoint_concat = midpoint_concat_group(quantizer)
    plus_minus = plus_minus_configuration(quantizer)
    concat = concat_configuration(quantizer)
    if midpoint_concat is not None and not symmetric_midpoint:
        raise ValueError("midpoint concatenation requires midpoint mode")
    if plus_minus is not None and not symmetric_midpoint:
        raise ValueError("plus-minus quantization requires midpoint mode")
    if plus_minus is not None:
        alpha, plus_minus_scale = plus_minus
        midpoint = 0.5 * (current + previous)
        quantized_plus = q8_fixed(
            midpoint + alpha * state_delta,
            plus_minus_scale,
        )
        quantized_minus = q8_fixed(
            midpoint - alpha * state_delta,
            plus_minus_scale,
        )
    elif concat is None:
        quantized_delta = quantize(
            state_delta,
            quantizer,
            delta_inverse_scale,
        )
        if symmetric_midpoint:
            quantized_midpoint = quantize(
                0.5 * (current + previous),
                quantizer,
                state_inverse_scale,
            )
        else:
            quantized_current = quantize(
                current,
                quantizer,
                state_inverse_scale,
            )
            quantized_previous = quantize(
                previous,
                quantizer,
                state_inverse_scale,
            )
    elif symmetric_midpoint:
        raise ValueError("concatenated quantization requires asymmetric mode")

    updated = current.clone()
    output_tiles, _ = delta_base.sparse_tiles()
    selected_by_column: dict[int, list[int]] = {}
    for row, column in output_tiles:
        selected_by_column.setdefault(column, []).append(row)

    for column_block, selected_rows in selected_by_column.items():
        begin = column_block * base.BLOCK
        end = begin + base.BLOCK
        rows_begin = min(selected_rows) * base.BLOCK
        rows_end = (max(selected_rows) + 1) * base.BLOCK
        if plus_minus is not None:
            alpha = plus_minus[0]
            correction = torch.bmm(
                quantized_plus[:, rows_begin:rows_end, :end],
                quantized_plus[:, begin:end, :end].mT,
            )
            correction -= torch.bmm(
                quantized_minus[:, rows_begin:rows_end, :end],
                quantized_minus[:, begin:end, :end].mT,
            )
            correction *= 0.5 / alpha
        elif midpoint_concat is not None:
            correction = concatenated_midpoint_correction(
                quantized_midpoint,
                quantized_delta,
                rows_begin=rows_begin,
                rows_end=rows_end,
                columns_begin=begin,
                columns_end=end,
                group=midpoint_concat,
            )
        elif concat is not None:
            correction = concatenated_asymmetric_correction(
                previous,
                current,
                state_delta,
                rows_begin=rows_begin,
                rows_end=rows_end,
                columns_begin=begin,
                columns_end=end,
                group=concat[0],
                alpha=concat[1],
                left_inverse_scale=concat[2],
                right_inverse_scale=concat[3],
            )
        elif symmetric_midpoint:
            correction = torch.bmm(
                quantized_midpoint[:, rows_begin:rows_end, :end],
                quantized_delta[:, begin:end, :end].mT,
            )
            correction += torch.bmm(
                quantized_delta[:, rows_begin:rows_end, :end],
                quantized_midpoint[:, begin:end, :end].mT,
            )
        else:
            correction = torch.bmm(
                quantized_current[:, rows_begin:rows_end, :end],
                quantized_delta[:, begin:end, :end].mT,
            )
            correction += torch.bmm(
                quantized_delta[:, rows_begin:rows_end, :end],
                quantized_previous[:, begin:end, :end].mT,
            )
        if (
            concat is None
            and midpoint_concat is None
            and plus_minus is None
            and column_block in repair_columns
            and repair_window
        ):
            repair_begin = max(0, end - repair_window)
            if symmetric_midpoint:
                exact_midpoint = 0.5 * (current + previous)
                exact_recent = torch.bmm(
                    exact_midpoint[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    state_delta[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
                exact_recent += torch.bmm(
                    state_delta[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    exact_midpoint[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
                quantized_recent = torch.bmm(
                    quantized_midpoint[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    quantized_delta[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
                quantized_recent += torch.bmm(
                    quantized_delta[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    quantized_midpoint[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
            else:
                exact_recent = torch.bmm(
                    current[:, rows_begin:rows_end, repair_begin:end],
                    state_delta[:, begin:end, repair_begin:end].mT,
                )
                exact_recent += torch.bmm(
                    state_delta[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    previous[:, begin:end, repair_begin:end].mT,
                )
                quantized_recent = torch.bmm(
                    quantized_current[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    quantized_delta[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
                quantized_recent += torch.bmm(
                    quantized_delta[
                        :, rows_begin:rows_end, repair_begin:end
                    ],
                    quantized_previous[
                        :, begin:end, repair_begin:end
                    ].mT,
                )
            correction += exact_recent - quantized_recent
        residual = (
            recovered[:, rows_begin:rows_end, begin:end] - correction
        )
        local_update_scale = update_scale * (
            gain_multiplier if column_block in gain_columns else 1.0
        )
        for row_block in selected_rows:
            row0 = row_block * base.BLOCK
            row1 = row0 + base.BLOCK
            local0 = row0 - rows_begin
            local1 = row1 - rows_begin
            proposal = (
                current[:, row0:row1, begin:end]
                + local_update_scale
                * gain5[None, None, begin:end]
                * residual[:, local0:local1]
                / current_diagonal[:, None, begin:end]
            )
            if row_block == column_block:
                proposal = torch.tril(proposal)
                local_diagonal = torch.arange(
                    base.BLOCK,
                    device=current.device,
                )
                residual_diagonal = (
                    recovered_diagonal[:, begin:end]
                    - correction[:, local_diagonal, local_diagonal]
                )
                proposal.diagonal(dim1=-2, dim2=-1).copy_(
                    torch.sqrt(
                        torch.clamp_min(
                            current_diagonal[:, begin:end].square()
                            + diagonal_scale
                            * diagonal_gain5[None, begin:end]
                            * residual_diagonal,
                            torch.finfo(torch.float32).tiny,
                        )
                    )
                )
            updated[:, row0:row1, begin:end] = proposal
    return updated


def direct_quantized_fifth(
    data: torch.Tensor,
    current: torch.Tensor,
    *,
    inverse_scale: float,
    update_scale: float,
    diagonal_scale: float,
    gain_columns: tuple[int, ...],
    gain_multiplier: float,
    recent_blocks: int = 0,
) -> torch.Tensor:
    """Approximate wave five with one fixed-scale E4 Gram of L4."""
    _, _ = data.shape[0], current.shape[0]
    gain5, diagonal_gain5 = delta_base.coordinates(4, current.device)
    current_diagonal = current.diagonal(dim1=-2, dim2=-1)
    quantized = q8_fixed(current, inverse_scale)
    updated = current.clone()
    output_tiles, _ = delta_base.sparse_tiles()
    selected_by_column: dict[int, list[int]] = {}
    for row, column in output_tiles:
        selected_by_column.setdefault(column, []).append(row)
    for column_block, selected_rows in selected_by_column.items():
        begin = column_block * base.BLOCK
        end = begin + base.BLOCK
        rows_begin = min(selected_rows) * base.BLOCK
        rows_end = (max(selected_rows) + 1) * base.BLOCK
        product = torch.bmm(
            quantized[:, rows_begin:rows_end, :end],
            quantized[:, begin:end, :end].mT,
        )
        recent_begin = max(0, end - recent_blocks * base.BLOCK)
        if recent_blocks:
            exact_recent = current[:, :, recent_begin:end].to(torch.float16)
            product += torch.bmm(
                exact_recent[:, rows_begin:rows_end, :],
                exact_recent[:, begin:end, :].mT,
                out_dtype=torch.float32,
            )
            product -= torch.bmm(
                quantized[:, rows_begin:rows_end, recent_begin:end],
                quantized[:, begin:end, recent_begin:end].mT,
            )
        else:
            product += (
                current[:, rows_begin:rows_end, begin:end]
                * current_diagonal[:, None, begin:end]
                - quantized[:, rows_begin:rows_end, begin:end]
                * quantized.diagonal(dim1=-2, dim2=-1)[
                    :, None, begin:end
                ]
            )
        residual = data[:, rows_begin:rows_end, begin:end] - product
        proposal = (
            current[:, rows_begin:rows_end, begin:end]
            + update_scale
            * gain5[None, None, begin:end]
            * residual
            / current_diagonal[:, None, begin:end]
        )
        if column_block in gain_columns:
            proposal = (
                current[:, rows_begin:rows_end, begin:end]
                + update_scale
                * gain_multiplier
                * gain5[None, None, begin:end]
                * residual
                / current_diagonal[:, None, begin:end]
            )
        local_diagonal = (
            torch.arange(base.BLOCK, device=current.device)
            + begin
            - rows_begin
        )
        diagonal_residual = residual[
            :, local_diagonal, torch.arange(base.BLOCK, device=current.device)
        ]
        proposal[
            :,
            local_diagonal,
            torch.arange(base.BLOCK, device=current.device),
        ] = torch.sqrt(
            torch.clamp_min(
                current_diagonal[:, begin:end].square()
                + diagonal_scale
                * diagonal_gain5[None, begin:end]
                * diagonal_residual,
                torch.finfo(torch.float32).tiny,
            )
        )
        updated[:, rows_begin:rows_end, begin:end] = proposal
    return updated


def final_output(
    data: torch.Tensor,
    current: torch.Tensor,
    fifth: torch.Tensor,
) -> torch.Tensor:
    output_tiles, history_tiles = delta_base.sparse_tiles()
    packed = fifth.to(torch.float16).to(torch.float32)
    hybrid_packed = base.select_tiles(current, packed, history_tiles)
    hybrid_output = base.select_tiles(current, fifth, output_tiles)
    return base.bridge(
        data,
        hybrid_packed,
        base_output=hybrid_output,
    )


def csv_values(encoded: str) -> tuple[float, ...]:
    return tuple(float(value) for value in encoded.split(","))


def score_location(
    data: torch.Tensor,
    factor: torch.Tensor,
) -> tuple[float, int, int]:
    maximum, normalized = base.scores(data, factor)
    score = float(maximum.max())
    linear = int(normalized.argmax())
    return score, linear // base.N, linear % base.N


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=48096)
    parser.add_argument("--cond", type=int, default=2)
    parser.add_argument("--state-scales", default="256,384")
    parser.add_argument("--delta-scales", default="8192,12288")
    parser.add_argument("--update-scales", default="0.9,0.95,1.0")
    parser.add_argument("--diagonal-scale", type=float, default=1.0)
    parser.add_argument("--modes", default="midpoint,asymmetric")
    parser.add_argument("--quantizers", default="fixed")
    parser.add_argument("--repair-columns", default="")
    parser.add_argument("--repair-windows", default="0")
    parser.add_argument("--gain-columns", default="")
    parser.add_argument("--gain-multipliers", default="1")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--top-k", type=int, default=0)
    args = parser.parse_args()
    torch.cuda.set_device(args.gpu)

    data = generate_input(
        args.batch,
        base.N,
        args.cond,
        args.seed,
        case="dense",
    )
    previous, current = delta_base.prefix_pair(data)
    state_delta = current - previous
    exact_fifth = delta_base.differential_fifth(
        previous,
        current,
        window=base.N,
        scale=0.95,
        diagonal_scale=args.diagonal_scale,
        mode="both",
        history_beta=0.0,
        sample_stride=0,
        sample_offset=0,
        recent_blocks=0,
    )
    exact_score = delta_base.score(
        data,
        final_output(data, current, exact_fifth),
    )
    print(
        "STATE",
        json.dumps(
            {
                "batch": args.batch,
                "delta_max": float(state_delta.abs().amax()),
                "delta_rms": float(torch.sqrt(torch.mean(state_delta**2))),
                "exact_score": exact_score,
                "seed": args.seed,
                "state_max": float(current.abs().amax()),
            },
            sort_keys=True,
        ),
        flush=True,
    )

    records = []
    for quantizer in args.quantizers.split(","):
        for state_scale in csv_values(args.state_scales):
            for delta_scale in csv_values(args.delta_scales):
                quantized_delta = quantize(
                    state_delta,
                    quantizer,
                    delta_scale,
                )
                quantized_midpoint = quantize(
                    0.5 * (current + previous),
                    quantizer,
                    state_scale,
                )
                diagnostics = {
                    "delta_relative_rmse": relative_rmse(
                        state_delta,
                        quantized_delta,
                    ),
                    "delta_scale": delta_scale,
                    "midpoint_relative_rmse": relative_rmse(
                        0.5 * (current + previous),
                        quantized_midpoint,
                    ),
                    "quantizer": quantizer,
                    "state_scale": state_scale,
                }
                if not args.summary_only:
                    print(
                        "FORMAT",
                        json.dumps(diagnostics, sort_keys=True),
                        flush=True,
                    )
                for mode in args.modes.split(","):
                    for repair_window in (
                        int(value)
                        for value in args.repair_windows.split(",")
                    ):
                        for update_scale in csv_values(args.update_scales):
                            for gain_multiplier in csv_values(
                                args.gain_multipliers
                            ):
                                fifth = quantized_fifth(
                                previous,
                                current,
                                state_inverse_scale=state_scale,
                                delta_inverse_scale=delta_scale,
                                update_scale=update_scale,
                                diagonal_scale=args.diagonal_scale,
                                symmetric_midpoint=mode == "midpoint",
                                quantizer=quantizer,
                                repair_columns=tuple(
                                    int(value)
                                    for value in args.repair_columns.split(",")
                                    if value
                                ),
                                repair_window=repair_window,
                                gain_columns=tuple(
                                    int(value)
                                    for value in args.gain_columns.split(",")
                                    if value
                                ),
                                gain_multiplier=gain_multiplier,
                                )
                                (
                                    score,
                                    score_batch,
                                    score_column,
                                ) = score_location(
                                    data,
                                    final_output(data, current, fifth),
                                )
                                record = {
                                    "delta_scale": delta_scale,
                                    "gain_multiplier": gain_multiplier,
                                    "mode": mode,
                                    "quantizer": quantizer,
                                    "repair_window": repair_window,
                                    "score": score,
                                    "score_batch": score_batch,
                                    "score_column": score_column,
                                    "state_scale": state_scale,
                                    "update_scale": update_scale,
                                }
                                records.append(record)
                                if not args.summary_only:
                                    print(
                                        "SCORE",
                                        json.dumps(record, sort_keys=True),
                                        flush=True,
                                    )
    print(
        "BEST",
        json.dumps(
            min(records, key=lambda item: item["score"]),
            sort_keys=True,
        ),
        flush=True,
    )
    for rank, record in enumerate(
        sorted(records, key=lambda item: item["score"])[
            : args.top_k
        ]
    ):
        print(
            "TOP",
            rank,
            json.dumps(record, sort_keys=True),
            flush=True,
        )


if __name__ == "__main__":
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        main()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
