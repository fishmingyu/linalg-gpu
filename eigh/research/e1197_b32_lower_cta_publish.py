"""E1197: publish the lower shared tile before cross-warp transpose reads."""

import json

from research import e1196_b32_lower_authoritative as base


NAME = "e1197_b32_lower_cta_publish"
OUTPUT = base.ROOT / "results/e1197_b32_lower_cta_publish.json"
ORIGINAL_SOURCE = base.candidate_source


def source():
    text = ORIGINAL_SOURCE().replace(base.NAME, NAME, 1)
    old = r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.'''
    new = r'''            asm volatile(
                "cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            // Both projections of the neighboring off-diagonal tile.'''
    if text.count(old) != 1:
        raise RuntimeError(f"cross publish anchor {text.count(old)}")
    return text.replace(old, new, 1)


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.candidate_source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1197 B32 lower tile with CTA publication"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
