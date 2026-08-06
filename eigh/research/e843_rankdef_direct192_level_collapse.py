"""E843: collapse rankdef512's positive n192 -> n96 level.

The production positive-rank384 solver first splits to two n192 children and
then splits each child again before solving four n96 leaves.  E842 introduced
an owned direct n192 reducer/solver.  This experiment reuses that exact asset
at the first child level and measures the complete rankdef512 parent.  It does
not modify ``submission.py``.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "73809c35442895f124817b6a8d733a129029603bbdf90474b79d7d8282cc6785"
OUTPUT = ROOT / "results/e843_rankdef_direct192_level_collapse.json"
PAIRS = 16
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(seed: int = 770003) -> torch.Tensor:
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(seed),
        "rankdef",
    )


@torch.no_grad()
def candidate_positive(data: torch.Tensor):
    """Root split followed by one direct n192 eigensolve level."""
    batch = data.shape[0]
    root_basis, children = sub._rankdef_positive384_root_split_one_sided(
        data
    )
    child_vectors, _ = sub._e842_direct_n192_eigh(children)

    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192],
        child_vectors[:batch],
        out=vectors[:, :, :192],
    )
    torch.bmm(
        root_basis[:, :, 192:],
        child_vectors[batch:],
        out=vectors[:, :, 192:],
    )

    # Retain production's root-boundary Rayleigh--Ritz and sparse global
    # cleanup.  Only the child-level mathematical DAG changes.
    root_window = vectors[:, :, 176:208]
    _, root_rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation

    aq = data @ vectors
    rayleigh = vectors.mT @ aq
    values = rayleigh.diagonal(dim1=-2, dim2=-1)
    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    rows = rayleigh.gather(
        1, indices[:, :, None].expand(-1, -1, 384)
    )
    local = rows.gather(
        2, indices[:, None, :].expand(-1, 16, -1)
    )
    local_values, rotation = torch.linalg.eigh(local)
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values = values.clone()
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 384, -1)
    )
    return vectors, values


@contextmanager
def patched(candidate: bool):
    sub._rankdef_positive384_fast = (
        candidate_positive if candidate else ORIGINAL_POSITIVE
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE


@torch.no_grad()
def run_parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix()

    production_output = run_parent(data, False)
    candidate_output = run_parent(data, True)
    checks = {
        "production": list(check_implementation(data, production_output)),
        "candidate": list(check_implementation(data, candidate_output)),
        "candidate_finite": bool(
            torch.isfinite(candidate_output[0]).all()
            and torch.isfinite(candidate_output[1]).all()
        ),
    }
    if not checks["candidate"][0] or not checks["candidate_finite"]:
        result = {
            "experiment": "E843 rankdef direct-n192 level collapse",
            "source_hash": observed,
            "checks": checks,
            "decision": "NO_GO_CORRECTNESS",
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return

    # Compile/warm both paths before alternating source-attributed timings.
    run_parent(data, False)
    run_parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(PAIRS):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for is_candidate in order:
            name = "candidate" if is_candidate else "production"
            row[name] = elapsed(lambda c=is_candidate: run_parent(data, c))
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"pair={index + 1:02d}/{PAIRS} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )

    timing = {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E843 rankdef direct-n192 level collapse",
        "source_hash": observed,
        "checks": checks,
        "timing": timing,
        "decision": (
            "GO" if timing["paired_saving_median_ms"] >= 1.0
            and timing["wins"] >= 12 else "NO_GO_PARENT_BELOW_1MS"
        ),
    }
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
