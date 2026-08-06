"""E962: mathematical screen for a truncated rowscale eigensolver.

This is deliberately an oracle experiment: generator labels select only the
rowscale matrices.  It does not propose label-based production dispatch.  The
question is whether a value-derived monotone-scale classifier would have a
useful low-rank/block-diagonal algorithm behind it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference as ref
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e962_mixed1024_rowscale_truncation_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def mixed(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    seed = benchmark_input_seed(declared)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    return data, labels


@torch.no_grad()
def solve(matrix: torch.Tensor, rank: int):
    batch, n, _ = matrix.shape
    values, vectors = torch.linalg.eigh(matrix[:, :rank, :rank])
    q = torch.zeros_like(matrix)
    q[:, :rank, :rank] = vectors
    tail = torch.arange(rank, n, device=matrix.device)
    q[:, tail, tail] = 1.0
    l = torch.zeros((batch, n), device=matrix.device)
    l[:, :rank] = values
    l, order = l.sort(dim=1)
    q = q.gather(2, order[:, None, :].expand(-1, n, -1))
    return q, l


def elapsed(function, repeats=7):
    function(); torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data, labels = mixed()
    rowscale = data[labels == ref._MIXED_PROFILES.index("rowscale")].contiguous()
    trials = []
    for rank in (64, 96, 128, 160, 192, 256, 320, 384, 512, 640, 768):
        output = solve(rowscale, rank)
        checker = list(check_implementation(rowscale, output))
        timing = elapsed(lambda rank=rank: solve(rowscale, rank))
        trials.append({"rank": rank, "checker": checker, "timing": timing})
        print(rank, checker, timing, flush=True)
    result = {
        "experiment": "E962 oracle rowscale leading-block truncation",
        "submission_sha256": observed,
        "rowscale_count": int(rowscale.shape[0]),
        "trials": trials,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
