"""E1199: read shifted diagonal windows from the authoritative lower tile."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1197_b32_lower_cta_publish as publish


NAME = "e1199_b32_lower_mirrored_diagonal"
OUTPUT = base.ROOT / "results/e1199_b32_lower_mirrored_diagonal.json"
ORIGINAL_SOURCE = publish.source


def source():
    text = ORIGINAL_SOURCE().replace(publish.NAME, NAME, 1)
    diagonal_shared = "    __shared__ float diagonal_tile[4][32][32];"
    if text.count(diagonal_shared) != 1:
        raise RuntimeError("diagonal shared layout changed")
    text = text.replace(
        diagonal_shared,
        "    __shared__ float diagonal_tile[4][32][33];",
        1,
    )

    first_wait = r'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.'''
    published = r'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            // Diagonal tile H_k A_kk H_k.'''
    if text.count(first_wait) != 1:
        raise RuntimeError(f"diagonal publish anchor {text.count(first_wait)}")
    text = text.replace(first_wait, published, 1)

    access = "diagonal_tile[subgroup][row][j]"
    mirrored = (
        "diagonal_tile[subgroup][row > j ? row : j]"
        "[row > j ? j : row]"
    )
    if text.count(access) != 2:
        raise RuntimeError(f"diagonal access count {text.count(access)}")
    return text.replace(access, mirrored)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1199 B32 lower cross and mirrored diagonal"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
