"""E1727: fine-grained clock of the post-E1715 B32 normalization phase."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import torch

from research import e1710_b32_producer_block_clock as exp
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
exp.EXPECTED = "5331059b467444d6096d9f38b67cb1cf29bf87a3cb60656b3aa7f6ea36532b8b"
exp.OUTPUT = ROOT / "results/e1727_b32_normalization_fine_clock.json"
exp.NAME = "e1727_b32_normalization_fine_clock"
exp.SLOTS = 8
coarse_source = exp.source


def source():
    text = coarse_source()
    if text.count("* 5;") != 1:
        raise RuntimeError("timer stride anchor")
    text = text.replace("* 5;", "* 8;", 1)
    old_final = "timers[e1710_base + 4] = e1710_time();"
    if text.count(old_final) != 1:
        raise RuntimeError("final timer anchor")
    text = text.replace(old_final, "timers[e1710_base + 7] = e1710_time();", 1)

    begin = text.index('        } else {\n            if (rank == 0) {')
    end = text.index(
        '\n        // Prefix update completed concurrently in rank0 warp16.', begin
    )
    producer = text[begin:end]
    norm = '''                const float norm2 = warp_sum(x0 * x0 + x1 * x1);
                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;'''
    norm_new = '''                const float norm2 = warp_sum(x0 * x0 + x1 * x1);
                if (tid == 0) timers[e1710_base + 4] = e1710_time();
                const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;'''
    inverse = '''                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;'''
    inverse_new = '''                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                if (tid == 0) timers[e1710_base + 5] = e1710_time();
                x0 *= inverse_norm;'''
    stores = '''                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");'''
    stores_new = '''                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
                if (tid == 0) timers[e1710_base + 6] = e1710_time();
            }
            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");'''
    for old, new, label in (
        (norm, norm_new, "norm"),
        (inverse, inverse_new, "inverse"),
        (stores, stores_new, "stores"),
    ):
        if producer.count(old) != 1:
            raise RuntimeError(f"fine timer {label} anchor {producer.count(old)}")
        producer = producer.replace(old, new, 1)
    return text[:begin] + producer + text[end:]


exp.source = source
exp.kernel.cache_clear()


def summarize(timers):
    rows = []
    names = (
        "wait", "stage", "matvec", "norm_reduce",
        "scalar_math", "stores_chain_h", "barrier",
    )
    for column in range(1, exp.COLUMNS):
        block_count = (1024 - column - 2 + 31) // 32
        for block in range(1, block_count):
            values = [int(x) for x in timers[column, block]]
            if not all(values):
                raise RuntimeError((column, block, values))
            row = {
                name: (values[index + 1] - values[index]) / 1.0e6
                for index, name in enumerate(names)
            }
            row["total"] = (values[-1] - values[0]) / 1.0e6
            rows.append(row)
    fields = (*names, "total")
    return {
        "blocks": len(rows),
        "mean_ms": {k: sum(r[k] for r in rows) / len(rows) for k in fields},
        "median_ms": {k: statistics.median(r[k] for r in rows) for k in fields},
        "sum_ms_matrix0": {k: sum(r[k] for r in rows) for k in fields},
    }


@torch.no_grad()
def main():
    if exp.digest() != exp.EXPECTED:
        raise RuntimeError(exp.digest())
    band = exp.base.assets.common_band()
    reference = exp.chase(band.clone(), False)
    trial = exp.chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference[:2], trial[:2])
    result = {
        "experiment": "E1727 B32 normalization fine clock",
        "submission_sha256": exp.digest(),
        "equality": equality,
        "summary": summarize(trial[2].cpu()),
        "submission_modified": False,
    }
    exp.OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
