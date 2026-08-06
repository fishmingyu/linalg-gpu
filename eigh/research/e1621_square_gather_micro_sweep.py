"""E1621: actual-geometry generic versus Triton square column gather."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "27282af13b083bb3aeab3c1491b1c706d3c4f13634fbb84dfb573f76bd785319"
OUTPUT = ROOT / "results/e1621_square_gather_micro_sweep.json"
GEOMETRIES = (
    (40, 352), (60, 352), (640, 384), (64, 384), (16, 384),
    (128, 512), (32, 512), (8, 512), (60, 768), (4, 1024),
)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(source, order, pairs=80):
    batch, n, _ = source.shape
    functions = {
        "torch": lambda: source.gather(2, order[:, None, :].expand(-1, n, -1)),
        "triton": lambda: sub._e160_gather_columns(source, order),
    }
    outputs = {name: function() for name, function in functions.items()}
    bitwise = bool(torch.equal(outputs["torch"], outputs["triton"]))
    del outputs
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}; savings = []
    for index in range(pairs):
        sequence = tuple(functions) if index % 2 == 0 else tuple(reversed(functions)); row = {}
        for name in sequence:
            row[name] = elapsed(functions[name]); samples[name].append(row[name])
        savings.append(row["torch"] - row["triton"])
    return {
        "batch": batch, "n": n, "bitwise": bitwise,
        "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(digest)
    rows = []
    generator = torch.Generator(device="cuda").manual_seed(1621)
    for batch, n in GEOMETRIES:
        source = torch.randn((batch, n, n), device="cuda", generator=generator)
        order = torch.argsort(torch.randn((batch, n), device="cuda", generator=generator), dim=1)
        row = paired(source, order); rows.append(row); print(row, flush=True)
        del source, order
    result = {
        "experiment": "E1621 square gather actual-geometry micro sweep",
        "submission_sha256": digest, "rows": rows,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(OUTPUT, flush=True)


if __name__ == "__main__": main()
