"""E1190: remove the redundant warp barrier after owned cp.async waits."""

from __future__ import annotations

import json
from pathlib import Path

from research import e1057_b32_publish_barrier as harness
from research import e1179_b32_chain_aligned_float4 as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8b3dc84981784625da841829bd5fe6577f7d367bb69380e2ef425ef2b345a28c"
OUTPUT = ROOT / "results/e1190_b32_owned_wait_no_syncwarp.json"
NAME = "e1190_b32_owned_wait_no_syncwarp"


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    anchor = r'''            }
            __syncwarp();
            {
                const int half_lane = lane & 15;'''
    replacement = r'''            }
            {
                const int half_lane = lane & 15;'''
    if text.count(anchor) != 2:
        raise RuntimeError(f"owned wait anchor {text.count(anchor)}")
    return text.replace(anchor, replacement)


def main():
    base.EXPECTED = EXPECTED
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1190 owned B32 cp.async wait without syncwarp"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
