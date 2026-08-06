"""Static arithmetic ledger for E818 dense2048 direct four-way splitting.

No CUDA kernels are launched and production is not monkey-patched.  Counts
are normalized to one batch8 n2048 square GEMM.  A batch16 n1024 square GEMM
therefore costs 1/4 equivalent by arithmetic volume.
"""

from __future__ import annotations

import json


ROOT_MS = 12.271040
CHILD_MS = 6.132032
SERIOUS_SAVING_MS = 4.0


def newton_sign_equivalents(batch_scale: float, steps: int) -> float:
    # Each cubic Newton--Schulz sign iteration uses S@S and S@(S@S).
    return batch_scale * 2.0 * steps


def main() -> None:
    production_sign = (
        newton_sign_equivalents(1.0, 3)
        + newton_sign_equivalents(0.25, 5)
    )
    production_filter = 4.0 + 0.25 * 4.0
    production_transforms = 2.0 + 0.25 * 2.0
    production_regular = (
        production_sign + production_filter + production_transforms
    )

    three_threshold_unconditioned = 18.0 + 1.5 + 2.0
    three_threshold_conditioned = 18.0 + 10.0 + 2.0

    # Two-bit encoding:
    #   Sm = sign(A-t2 I)
    #   So = sign((A-t1 I)(A-t3 I)).
    # A^2 costs one GEMM; Sm needs root3; So needs child-sharp5 because its
    # normalized interior magnitude begins near 0.16.  Two factorized bit
    # applications per checkpoint cost two full GEMMs each.
    two_bit = 1.0 + 6.0 + 10.0 + 4.0 + 2.0

    x = 0.16
    convergence = [x]
    for _ in range(5):
        x = 1.5 * x - 0.5 * x**3
        convergence.append(x)

    result = {
        "production_root_child_ms": ROOT_MS + CHILD_MS,
        "required_direct_fourway_ms": ROOT_MS + CHILD_MS - SERIOUS_SAVING_MS,
        "full_root_gemm_equivalents": {
            "production": {
                "sign": production_sign,
                "range_filter": production_filter,
                "basis_transforms": production_transforms,
                "total_regular": production_regular,
            },
            "three_threshold_unconditioned_lower_envelope": (
                three_threshold_unconditioned
            ),
            "three_threshold_conditioning_equivalent": (
                three_threshold_conditioned
            ),
            "two_bit_conditioning_equivalent": two_bit,
        },
        "quadratic_outer_sign_convergence_from_0_16": convergence,
        "decision": "STATIC_NO_GO",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
