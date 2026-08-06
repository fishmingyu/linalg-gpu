"""E1207: coalesced shared-tile mirror at the main/tail B32 boundary."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1205_b32_lower_main_hybrid_tail as hybrid


NAME = "e1207_b32_lower_tiled_mirror"
OUTPUT = base.ROOT / "results/e1207_b32_lower_tiled_mirror.json"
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
            const int mirror_tiles = (live + 31) >> 5;
            const int local_row = tid >> 5;
            const int local_column = tid & 31;
            for (int tile_row = 0; tile_row < mirror_tiles; ++tile_row) {
                for (int tile_column = 0;
                     tile_column <= tile_row; ++tile_column) {
                    const int packed =
                        (tile_row * (tile_row + 1) >> 1) + tile_column;
                    if ((packed & 3) != rank) continue;
                    const int row = output_column
                        + (tile_row << 5) + local_row;
                    const int column = output_column
                        + (tile_column << 5) + local_column;
                    if (row < n && column < n && row > column)
                        diagonal_tile[0][local_row][local_column]
                            = matrices[matrix_base + (long long)row * n
                                       + column];
                    __syncthreads();
                    const int upper_row = output_column
                        + (tile_column << 5) + local_row;
                    const int upper_column = output_column
                        + (tile_row << 5) + local_column;
                    if (upper_row < n && upper_column < n
                        && upper_row < upper_column) {
                        matrices[matrix_base
                            + (long long)upper_row * n + upper_column]
                            = diagonal_tile[0][local_column][local_row];
                    }
                    __syncthreads();
                }
            }'''
    if text.count(old) != 1:
        raise RuntimeError("mirror loop anchor changed")
    return text.replace(old, new, 1)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1207 lower-main with tiled trailing mirror"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
