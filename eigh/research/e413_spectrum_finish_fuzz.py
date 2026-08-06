"""Fuzz the FP16-prefix/FP32-finish spectrum solver on mixed512 rotations."""

from __future__ import annotations

import json

from eval import _combine
from reference import check_implementation, generate_input
import submission as sub
from research.benchmark_inputs import benchmark_input_seed
from research.e412_spectrum_fp32_finish import candidate


GLOBAL_SEEDS = (
    1,
    2,
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    31,
    42,
    97,
    123,
    257,
    1021,
    4099,
    5907,
    65537,
    99173,
    104729,
    524287,
    900001,
    15485863,
    20260703,
)


def main() -> None:
    rows = []
    for global_seed in GLOBAL_SEEDS:
        seed = benchmark_input_seed(_combine(770001, global_seed))
        data = generate_input(640, 512, 2, seed, "mixed")
        matrix = data[sub.mixed_profile_masks(data)["spectrum"]].contiguous()
        production = check_implementation(
            matrix, sub._e211_mixed_spectrum512(matrix)
        )
        finish = check_implementation(
            matrix,
            candidate(
                matrix,
                half_steps=17,
                float_steps=1,
                finish_precision="highest",
            ),
        )
        row = {
            "global_seed": global_seed,
            "input_seed": seed,
            "batch": int(matrix.shape[0]),
            "production_pass": production[0],
            "production_message": production[1],
            "finish_pass": finish[0],
            "finish_message": finish[1],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    print(
        json.dumps(
            {
                "production_passed": sum(
                    row["production_pass"] for row in rows
                ),
                "finish_passed": sum(row["finish_pass"] for row in rows),
                "total": len(rows),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
