"""E1202: lower-only B32 with diamond overlap only for block_count >= 17."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1200_b32_lower_prefix as full_lower


NAME = "e1202_b32_lower_main_diamond"
OUTPUT = base.ROOT / "results/e1202_b32_lower_main_diamond.json"
ORIGINAL_SOURCE = full_lower.source


def source():
    text = ORIGINAL_SOURCE().replace(full_lower.NAME, NAME, 1)
    first = r'''        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3;'''
    first_main = r'''        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 17;'''
    second = r'''        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3;'''
    second_main = r'''        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 17;'''
    if text.count(first) != 1 or text.count(second) != 1:
        raise RuntimeError("diamond threshold anchor changed")
    return text.replace(first, first_main, 1).replace(
        second, second_main, 1
    )


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1202 lower-only B32 main diamond"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
