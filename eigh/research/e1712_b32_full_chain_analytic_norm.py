"""E1712: apply E1711's analytic Householder norm to the full B32 chain.

E1711 deliberately matched the common initial-reflector spelling, but the
generated diamond source spells the following-reflector block with four more
spaces.  This experiment covers those two remaining copies as well, so every
spatial reflector avoids the second 64-value warp reduction.
"""

from __future__ import annotations

from pathlib import Path

from research import e1711_b32_analytic_reflector_norm as exp


ROOT = Path(__file__).resolve().parents[1]
exp.NAME = "e1712_b32_full_chain_analytic_norm"
exp.OUTPUT = ROOT / "results/e1712_b32_full_chain_analytic_norm.json"
initial_only_source = exp.candidate_source


def full_chain_source():
    source = initial_only_source()
    old = '''                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''
    new = '''                const float norm2 = warp_sum(x0 * x0 + x1 * x1);
                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -norm : norm) : 0.0f;
                const float reflector_norm2 = lane == 0
                    ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f
                    ? rsqrtf(reflector_norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''
    count = source.count(old)
    if count != 2:
        raise RuntimeError(f"following normalization anchor count {count}")
    return source.replace(old, new)


exp.candidate_source = full_chain_source
exp.kernel.cache_clear()


if __name__ == "__main__":
    exp.main()
