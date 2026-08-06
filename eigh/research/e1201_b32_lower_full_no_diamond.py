"""E1201: test the complete lower-only B32 DAG without column overlap."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1200_b32_lower_prefix as full_lower


NAME = "e1201_b32_lower_full_no_diamond"
OUTPUT = base.ROOT / "results/e1201_b32_lower_full_no_diamond.json"
ORIGINAL_SOURCE = full_lower.source


def source():
    text = ORIGINAL_SOURCE().replace(full_lower.NAME, NAME, 1)
    old_first = r'''        const bool diamond_first =
            output_column < 1021
            && output_column + 1 < n - 2
            && block_count >= 3;'''
    old_second = r'''        const bool diamond_second =
            output_column > 0
            && output_column < 1022
            && previous_blocks >= 3;'''
    if text.count(old_first) != 1 or text.count(old_second) != 1:
        raise RuntimeError("diamond predicate anchor changed")
    return text.replace(
        old_first, "        const bool diamond_first = false;", 1
    ).replace(
        old_second, "        const bool diamond_second = false;", 1
    )


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1201 full lower-only B32 without diamond"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
