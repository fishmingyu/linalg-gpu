"""E1181: use a 16-warp named barrier for the dual-row B32 chain."""

from __future__ import annotations

import json
from pathlib import Path

from research import e1057_b32_publish_barrier as harness
from research import e1179_b32_chain_aligned_float4 as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1181_b32_chain_half_cta_barrier.json"
NAME = "e1181_b32_chain_half_cta_barrier"
CHAIN = "        // Generate v_0 directly from the target band column."
NAMED = ('if (warp < 16) asm volatile('
         '"bar.sync 1, 512;" ::: "memory");')


def source():
    text, old_name = harness.production_source()
    text = text.replace(old_name, NAME, 1)
    cursor = 0
    expected = (3, 4)
    for count in expected:
        start = text.find(CHAIN, cursor)
        if start < 0:
            raise RuntimeError("missing chain section")
        end = text.find("        cluster.sync();", start)
        if end < 0:
            raise RuntimeError("missing chain convergence")
        segment = text[start:end]
        if segment.count("__syncthreads();") != count:
            raise RuntimeError(
                f"chain barrier anchor {segment.count('__syncthreads();')}"
            )
        segment = segment.replace("__syncthreads();", NAMED)
        text = text[:start] + segment + text[end:]
        cursor = start + len(segment)
    if text.count(NAMED) != sum(expected):
        raise RuntimeError(f"named barrier count {text.count(NAMED)}")
    return text


def main():
    base.NAME = NAME
    base.OUTPUT = OUTPUT
    base.source = source
    base.kernel.cache_clear()
    base.main()
    result = json.loads(OUTPUT.read_text())
    result["experiment"] = "E1181 half-CTA B32 chain named barrier"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
