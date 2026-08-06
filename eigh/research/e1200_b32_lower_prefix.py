"""E1200: complete lower-authoritative B32 reads for the prefix update."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1199_b32_lower_mirrored_diagonal as mirrored


NAME = "e1200_b32_lower_prefix"
OUTPUT = base.ROOT / "results/e1200_b32_lower_prefix.json"
ORIGINAL_SOURCE = mirrored.source


def source():
    text = ORIGINAL_SOURCE().replace(mirrored.NAME, NAME, 1)
    old = r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base + (long long)prefix_row * n
                                + first_support + j] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const float updated = matrices[
                    matrix_base + (long long)prefix_row * n
                    + first_support + j] - 2.0f * dot * vectors[0][j];
                matrices[matrix_base + (long long)prefix_row * n
                         + first_support + j] = updated;
                matrices[matrix_base + (long long)(first_support + j) * n
                         + prefix_row] = updated;
            }'''
    new = r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base
                                + (long long)(first_support + j) * n
                                + prefix_row] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                matrices[lower] -= 2.0f * dot * vectors[0][j];
            }'''
    if text.count(old) != 1:
        raise RuntimeError(f"prefix anchor {text.count(old)}")
    return text.replace(old, new, 1)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1200 complete lower-authoritative B32 reads"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
