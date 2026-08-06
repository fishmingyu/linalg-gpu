"""E1198: isolate lower-only B32 math with adjacent-column diamond disabled."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1197_b32_lower_cta_publish as publish


NAME = "e1198_b32_lower_no_diamond"
OUTPUT = base.ROOT / "results/e1198_b32_lower_no_diamond.json"
ORIGINAL_SOURCE = publish.source


def source():
    text = ORIGINAL_SOURCE().replace(publish.NAME, NAME, 1)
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
    result["experiment"] = "E1198 B32 lower-only without diamond overlap"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
