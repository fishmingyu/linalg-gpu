"""E1203: lower-only B32, serial only at the failing 16-block wave."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1200_b32_lower_prefix as full_lower


NAME = "e1203_b32_lower_skip16"
OUTPUT = base.ROOT / "results/e1203_b32_lower_skip16.json"
ORIGINAL_SOURCE = full_lower.source


def source():
    text = ORIGINAL_SOURCE().replace(full_lower.NAME, NAME, 1)
    first = r'''        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3;'''
    first_skip = r'''        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3
            && block_count != 16;'''
    second = r'''        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3;'''
    second_skip = r'''        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3
            && previous_blocks != 16;'''
    if text.count(first) != 1 or text.count(second) != 1:
        raise RuntimeError("diamond predicate anchor changed")
    return text.replace(first, first_skip, 1).replace(
        second, second_skip, 1
    )


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1203 lower-only B32 skip block_count 16"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
