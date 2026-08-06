#!/usr/bin/env python3
"""Hybrid exact/FP4 adjacent-state fifth-wave oracle for n=4096.

Keep the numerically sensitive early active columns in the exact
adjacent-state update and use native-aligned E2M1 block-32 quantization for
the remaining columns.  This isolates the smallest FP16 prefix required to
make the FP4 tail pass the reconstruction checker.
"""

from __future__ import annotations

import argparse
import json

import torch

from reference import generate_input
import oracle_n4096_active_tail_fixed_fp8_root as oracle
import oracle_n4096_active_tail_block32_fp4_root as fp4
import oracle_n4096_fourfull_sparse_fifth_gpu1 as base
import oracle_n4096_local_differential_wave_gpu1 as delta_base


oracle.q8_grouped = fp4.q4_grouped


def q4_fixed(value: torch.Tensor, inverse_scale: float) -> torch.Tensor:
    normalized = torch.clamp(value * inverse_scale, -6.0, 6.0)
    levels = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        dtype=value.dtype,
        device=value.device,
    )
    magnitude = normalized.abs()
    quantized = levels[
        (magnitude[..., None] - levels).abs().argmin(dim=-1)
    ]
    return torch.copysign(quantized, normalized) / inverse_scale


def q4_grouped_power2(
    value: torch.Tensor,
    group: int,
    target: float,
) -> torch.Tensor:
    grouped = value.reshape(
        *value.shape[:-1],
        value.shape[-1] // group,
        group,
    )
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    safe = (maximum / target).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    scale = torch.exp2(torch.ceil(torch.log2(safe)))
    scale = torch.where(maximum > 0.0, scale, torch.ones_like(scale))
    magnitude = grouped.abs() / scale
    levels = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        dtype=grouped.dtype,
        device=grouped.device,
    )
    quantized = levels[
        (magnitude[..., None] - levels).abs().argmin(dim=-1)
    ]
    return (
        torch.copysign(quantized, grouped) * scale
    ).reshape_as(value)


def q4_tiled_power2(
    value: torch.Tensor,
    columns: int,
    rows: int,
    target: float,
) -> torch.Tensor:
    batch, height, width = value.shape
    tiled = value.reshape(
        batch,
        height // rows,
        rows,
        width // columns,
        columns,
    )
    maximum = tiled.abs().amax(dim=(2, 4), keepdim=True)
    safe = (maximum / target).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    scale = torch.exp2(torch.ceil(torch.log2(safe)))
    scale = torch.where(maximum > 0.0, scale, torch.ones_like(scale))
    magnitude = tiled.abs() / scale
    levels = torch.tensor(
        (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
        dtype=tiled.dtype,
        device=tiled.device,
    )
    quantized = levels[
        (magnitude[..., None] - levels).abs().argmin(dim=-1)
    ]
    return (
        torch.copysign(quantized, tiled) * scale
    ).reshape_as(value)


oracle.q8_fixed = q4_fixed


def csv_ints(encoded: str) -> tuple[int, ...]:
    return tuple(int(value) for value in encoded.split(","))


def csv_floats(encoded: str) -> tuple[float, ...]:
    return tuple(float(value) for value in encoded.split(","))


def hybrid_columns(
    exact: torch.Tensor,
    approximate: torch.Tensor,
    cutoff: int,
) -> torch.Tensor:
    """Use exact fifth-wave columns below cutoff and FP4 at/above cutoff."""
    hybrid = approximate.clone()
    for column in range(cutoff):
        begin = column * base.BLOCK
        end = begin + base.BLOCK
        hybrid[:, :, begin:end] = exact[:, :, begin:end]
    return hybrid


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--seed", type=int, default=48096)
    parser.add_argument("--cond", type=int, default=2)
    parser.add_argument("--cutoffs", default="12,13,14,15,16,17,18")
    parser.add_argument(
        "--update-scales",
        default="0.825,0.85,0.875,0.9,0.925,0.95",
    )
    parser.add_argument("--quantizers", default="block32")
    parser.add_argument("--state-scales", default="384")
    parser.add_argument("--delta-scales", default="10240")
    parser.add_argument("--modes", default="asymmetric")
    parser.add_argument("--block-scale-targets", default="0")
    parser.add_argument("--algorithms", default="differential")
    parser.add_argument("--scale-row-groups", default="1")
    parser.add_argument(
        "--head",
        choices=("differential", "production"),
        default="differential",
    )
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
    if args.head == "production":
        exact = base.wave(data, current, 4)
    else:
        exact = delta_base.differential_fifth(
            previous,
            current,
            window=base.N,
            scale=0.95,
            diagonal_scale=1.0,
            mode="both",
            history_beta=0.0,
            sample_stride=0,
            sample_offset=0,
            recent_blocks=0,
        )
    exact_score, exact_batch, exact_column = oracle.score_location(
        data,
        oracle.final_output(data, current, exact),
    )
    print(
        "STATE",
        json.dumps(
            {
                "batch": args.batch,
                "cond": args.cond,
                "exact_batch": exact_batch,
                "exact_column": exact_column,
                "exact_score": exact_score,
                "seed": args.seed,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    records: list[dict[str, float | int]] = []
    for algorithm in args.algorithms.split(","):
      for quantizer in args.quantizers.split(","):
       for scale_row_group in csv_ints(args.scale_row_groups):
        for block_scale_target in csv_floats(args.block_scale_targets):
            if quantizer.startswith("block"):
                if block_scale_target > 0.0:
                    if scale_row_group == 1:
                        oracle.q8_grouped = (
                            lambda value, group,
                            target=block_scale_target:
                            q4_grouped_power2(value, group, target)
                        )
                    else:
                        oracle.q8_grouped = (
                            lambda value, group,
                            rows=scale_row_group,
                            target=block_scale_target:
                            q4_tiled_power2(
                                value,
                                group,
                                rows,
                                target,
                            )
                        )
                else:
                    oracle.q8_grouped = fp4.q4_grouped
            for mode in args.modes.split(","):
                for state_scale in csv_floats(args.state_scales):
                    for delta_scale in csv_floats(args.delta_scales):
                        for update_scale in csv_floats(
                            args.update_scales
                        ):
                            if algorithm == "differential":
                                approximate = oracle.quantized_fifth(
                                    previous,
                                    current,
                                    state_inverse_scale=state_scale,
                                    delta_inverse_scale=delta_scale,
                                    update_scale=update_scale,
                                    diagonal_scale=1.0,
                                    symmetric_midpoint=mode == "midpoint",
                                    quantizer=quantizer,
                                    repair_columns=(),
                                    repair_window=0,
                                    gain_columns=(),
                                    gain_multiplier=1.0,
                                )
                            elif algorithm == "direct":
                                if block_scale_target <= 0.0:
                                    raise ValueError(
                                        "direct needs a power2 target"
                                    )
                                oracle.q8_fixed = (
                                    lambda value, inverse_scale,
                                    target=block_scale_target:
                                    q4_grouped_power2(
                                        value,
                                        32,
                                        target,
                                    )
                                )
                                approximate = (
                                    oracle.direct_quantized_fifth(
                                        data,
                                        current,
                                        inverse_scale=1.0,
                                        update_scale=update_scale,
                                        diagonal_scale=1.0,
                                        gain_columns=(),
                                        gain_multiplier=1.0,
                                    )
                                )
                            else:
                                raise ValueError(algorithm)
                            for cutoff in csv_ints(args.cutoffs):
                                fifth = hybrid_columns(
                                    exact,
                                    approximate,
                                    cutoff,
                                )
                                (
                                    score,
                                    score_batch,
                                    score_column,
                                ) = oracle.score_location(
                                    data,
                                    oracle.final_output(
                                        data,
                                        current,
                                        fifth,
                                    ),
                                )
                                record = {
                                    "algorithm": algorithm,
                                    "cutoff": cutoff,
                                    "block_scale_target":
                                        block_scale_target,
                                    "delta_scale": delta_scale,
                                    "mode": mode,
                                    "quantizer": quantizer,
                                    "scale_row_group": scale_row_group,
                                    "score": score,
                                    "score_batch": score_batch,
                                    "score_column": score_column,
                                    "state_scale": state_scale,
                                    "update_scale": update_scale,
                                }
                                records.append(record)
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


if __name__ == "__main__":
    main()
