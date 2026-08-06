"""E1204: add one tail-diamond readiness block for lower-only windows."""

import json

from research import e1196_b32_lower_authoritative as base
from research import e1200_b32_lower_prefix as full_lower


NAME = "e1204_b32_lower_tail_dep2"
OUTPUT = base.ROOT / "results/e1204_b32_lower_tail_dep2.json"
ORIGINAL_SOURCE = full_lower.source


def source():
    text = ORIGINAL_SOURCE().replace(full_lower.NAME, NAME, 1)
    initial = r'''                    while (atomicAdd((int*)&ready0[1], 0) < epoch)
                        __nanosleep(64);'''
    initial_dep2 = r'''                    const int first_dependency =
                        previous_blocks < 17
                            ? min(2, previous_blocks - 1) : 1;
                    while (atomicAdd(
                               (int*)&ready0[first_dependency], 0) < epoch)
                        __nanosleep(64);'''
    dependency = r'''            const int dependency = min(block + 1, previous_blocks - 1);'''
    dependency_dep2 = r'''            const int dependency = min(
                block + (previous_blocks < 17 ? 2 : 1),
                previous_blocks - 1);'''
    if text.count(initial) != 1 or text.count(dependency) != 1:
        raise RuntimeError("tail readiness anchor changed")
    return text.replace(initial, initial_dep2, 1).replace(
        dependency, dependency_dep2, 1
    )


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1204 lower-only B32 tail dependency +2"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
