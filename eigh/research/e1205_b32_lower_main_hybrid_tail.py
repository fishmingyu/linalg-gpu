"""E1205: lower-only main diamond, one mirror, production tail diamond."""

import json

from research import e1057_b32_publish_barrier as harness
from research import e1196_b32_lower_authoritative as base


NAME = "e1205_b32_lower_main_hybrid_tail"
OUTPUT = base.ROOT / "results/e1205_b32_lower_main_hybrid_tail.json"


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)

    diagonal_shared = "    __shared__ float diagonal_tile[4][32][32];"
    lower_shared = "    __shared__ float lower_tile[4][32][32];"
    if text.count(diagonal_shared) != 1 or text.count(lower_shared) != 1:
        raise RuntimeError("shared layout anchor changed")
    text = text.replace(
        diagonal_shared,
        "    __shared__ float diagonal_tile[4][32][33];",
        1,
    ).replace(
        lower_shared,
        "    __shared__ float lower_tile[4][32][33];",
        1,
    )

    epoch = "        const int epoch = output_column;\n"
    transition = epoch + r'''        const bool lower_only = block_count >= 17;
        // The main diamond keeps only the lower triangle.  At the sole
        // transition into the production tail schedule, restore symmetry
        // once so its two-orientation wavefront starts from coherent state.
        if (block_count == 16 && previous_blocks == 17) {
            cluster.sync();
            for (int index = rank * blockDim.x + tid;
                 index < n * n; index += 4 * blockDim.x) {
                const int row = index / n;
                const int column = index - row * n;
                if (row > column) {
                    matrices[matrix_base + (long long)column * n + row]
                        = matrices[matrix_base + (long long)row * n + column];
                }
            }
            cluster.sync();
        }
'''
    if text.count(epoch) != 1:
        raise RuntimeError("transition anchor changed")
    text = text.replace(epoch, transition, 1)

    upper_copy_if = (
        "                    if (row < length && lane < prefetch_next_length) {"
    )
    if text.count(upper_copy_if) != 1:
        raise RuntimeError("upper copy condition changed")
    text = text.replace(
        upper_copy_if,
        "                    if (!lower_only && row < length "
        "&& lane < prefetch_next_length) {",
        1,
    )

    first_wait = r'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.'''
    first_publish = r'''            if (block + 1 < block_count) {
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncthreads();

            // Diagonal tile H_k A_kk H_k.'''
    if text.count(first_wait) != 1:
        raise RuntimeError("diagonal publish anchor changed")
    text = text.replace(first_wait, first_publish, 1)

    diagonal_access = "diagonal_tile[subgroup][row][j]"
    diagonal_hybrid = (
        "(lower_only ? diagonal_tile[subgroup][row > j ? row : j]"
        "[row > j ? j : row] : diagonal_tile[subgroup][row][j])"
    )
    if text.count(diagonal_access) != 2:
        raise RuntimeError("diagonal access count changed")
    text = text.replace(diagonal_access, diagonal_hybrid)

    prefix = r'''            for (int j = lane; j < first_length; j += 32) {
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
    prefix_hybrid = r'''            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                const long long upper = matrix_base
                    + (long long)prefix_row * n + first_support + j;
                dot += matrices[lower_only ? lower : upper] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                const long long upper = matrix_base
                    + (long long)prefix_row * n + first_support + j;
                const float updated = matrices[lower_only ? lower : upper]
                    - 2.0f * dot * vectors[0][j];
                matrices[lower] = updated;
                if (!lower_only) matrices[upper] = updated;
            }'''
    if text.count(prefix) != 1:
        raise RuntimeError("prefix update anchor changed")
    text = text.replace(prefix, prefix_hybrid, 1)

    upper_projection = "upper_tile[subgroup][row][j]"
    upper_hybrid = (
        "(lower_only ? lower_tile[subgroup][j][row] "
        ": upper_tile[subgroup][row][j])"
    )
    if text.count(upper_projection) != 2:
        raise RuntimeError("upper cross access count changed")
    # The first occurrence is the projection.  The second is inside the
    # upper update, which is skipped in lower-only mode but stays valid tail.
    text = text.replace(upper_projection, upper_hybrid)

    upper_loop = r'''            for (int row = local_warp; row < length; row += local_warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated =
                        (lower_only ? lower_tile[subgroup][j][row] : upper_tile[subgroup][row][j])
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }'''
    upper_loop_tail = r'''            if (!lower_only) {
                for (int row = local_warp; row < length; row += local_warps) {
                    for (int j = lane; j < next_length; j += 32) {
                        const float updated =
                            upper_tile[subgroup][row][j]
                            - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                            - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                            + 4.0f * vectors[block][row] * cross_scalar
                                * vectors[block + 1][j];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + next_start + j] = updated;
                    }
                }
            }'''
    if text.count(upper_loop) != 1:
        raise RuntimeError(f"upper loop anchor {text.count(upper_loop)}")
    text = text.replace(upper_loop, upper_loop_tail, 1)

    tail_upper = r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;'''
    tail_upper_conditional = r'''                            if (!lower_only)
                                matrices[matrix_base
                                    + (long long)(support_start + j) * n
                                    + tail_start] = updated;'''
    if text.count(tail_upper) != 1:
        raise RuntimeError("tail upper store anchor changed")
    return text.replace(tail_upper, tail_upper_conditional, 1)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1205 lower-main / mirrored / production-tail B32"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
