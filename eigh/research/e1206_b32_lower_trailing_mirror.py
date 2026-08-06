"""E1206: mirror only the live trailing matrix at the lower-to-tail switch."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1205_b32_lower_main_hybrid_tail as hybrid


NAME = "e1206_b32_lower_trailing_mirror"
OUTPUT = base.ROOT / "results/e1206_b32_lower_trailing_mirror.json"
ORIGINAL_SOURCE = hybrid.source


def source():
    text = ORIGINAL_SOURCE().replace(hybrid.NAME, NAME, 1)
    old = r'''            for (int index = rank * blockDim.x + tid;
                 index < n * n; index += 4 * blockDim.x) {
                const int row = index / n;
                const int column = index - row * n;
                if (row > column) {
                    matrices[matrix_base + (long long)column * n + row]
                        = matrices[matrix_base + (long long)row * n + column];
                }
            }'''
    new = r'''            const int live = n - output_column;
            for (int index = rank * blockDim.x + tid;
                 index < live * live; index += 4 * blockDim.x) {
                const int local_row = index / live;
                const int local_column = index - local_row * live;
                if (local_row > local_column) {
                    const int row = output_column + local_row;
                    const int column = output_column + local_column;
                    matrices[matrix_base + (long long)column * n + row]
                        = matrices[matrix_base + (long long)row * n + column];
                }
            }'''
    if text.count(old) != 1:
        raise RuntimeError("mirror range anchor changed")
    return text.replace(old, new, 1)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1206 lower-main with live trailing mirror"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
