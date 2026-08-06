"""BW462: BW461 packed factor with production's bank-safe PITCH=33 TRSM.

BW461 proved bitwise arithmetic equivalence but accidentally switched to an
older unpadded shared RHS layout.  This refinement keeps the exact production
n128 TRSM source and changes only global factor base/index expressions from
dense to packed lower-triangle addresses.
"""

from __future__ import annotations

import functools

import submission as sub
from research import bw461_n128_packed_factor as harness


NAME = "bw462_right_trsm128_packed_p32_pitch33"


def source() -> str:
    result = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 128;")
        .replace("constexpr int PANEL = 16;", "constexpr int PANEL = 32;")
        .replace("right_trsm160_block16_rows32", NAME)
    )
    old_base = (
        "const float* factor = lower + (long long)matrix_id * NN;"
    )
    if result.count(old_base) < 1:
        raise RuntimeError("dense factor-base template changed")
    result = result.replace(
        old_base,
        "const float* factor = lower + (long long)matrix_id * (N * (N + 1) / 2);",
    )
    result = result.replace(
        "factor[column * N + k]",
        "factor[column * (column + 1) / 2 + k]",
    )
    result = result.replace(
        "factor[column * N + column]",
        "factor[column * (column + 1) / 2 + column]",
    )
    return result


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


# The harness context resolves this symbol dynamically.  POTRF remains
# BW461's packed-output kernel; only its consumer is replaced here.
harness.packed_trsm_kernel = kernel


def main() -> None:
    result = harness.evaluate(stage_pairs=21, parent_pairs=25)
    result["candidate"] = "packed_n128_factor_with_production_pitch33_trsm"
    output = harness.ROOT / "results" / "bw462_n128_packed_factor_pitch33.json"
    output.write_text(__import__("json").dumps(result, indent=2) + "\n", encoding="utf-8")
    print(__import__("json").dumps({"decision": result["decision"], "stage_gate": result["stage_gate"], "parents": result["parents"]}, indent=2))
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()
