"""E845: use E842's direct n192 leaf in mixed512's lowrank subgroup.

The homogeneous rankdef benchmark has 1280 n192 children and is over the
occupancy crossover for the direct solver.  The mixed512 lowrank subgroup is
much smaller (about 86 parent rows / 172 n192 children), matching the batch
regime where E842 removed a complete n192->n96 spectral level profitably.
This harness changes only that subgroup solver and times the full mixed512
parent.  ``submission.py`` is never modified.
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


EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
OUTPUT = ROOT / "results/e849_mixed512_residual_selected_rr.json"
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
PAIRS = 20


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(seed: int = 770001) -> torch.Tensor:
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(seed),
        "mixed",
    )


@torch.no_grad()
def candidate_positive(data: torch.Tensor):
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_vectors, child_values = sub._e842_direct_n192_eigh(children)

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

    # Preserve the production root-boundary repair and global polishing.
    root_window = vectors[:, :, 176:208]
    root_values, rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ rotation
    # The direct child solve is substantially more orthogonal than the
    # approximate n96 recursion it replaces.  The enclosing n512 lowrank
    # solver already performs a full Newton step after embedding this basis,
    # so do not repeat a rank384 Gram/replay here.

    # Direct child values are already accurate away from the root boundary.
    # Select the remaining repair columns from the eigen residual rather than
    # materializing the full rank384 Rayleigh matrix.  AQ is required either
    # way; only a 16x16 local Rayleigh product follows it.
    values = torch.cat(
        (child_values[:batch], child_values[batch:]), dim=-1
    )
    values = values.clone()
    values[:, 176:208] = root_values
    aq = data @ vectors
    residual_score = (
        aq - vectors * values[:, None, :]
    ).square().sum(dim=1)
    indices = residual_score.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_product = aq.gather(2, gather)
    local_values, rotation = torch.linalg.eigh(
        selected.mT @ selected_product
    )
    vectors = vectors.clone()
    vectors.scatter_(2, gather, selected @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 384, -1)
    )
    return vectors, values


@contextmanager
def patched(candidate: bool):
    sub._e212_mixed_positive384_eigh = (
        candidate_positive if candidate else ORIGINAL_POSITIVE
    )
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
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
    production_output = parent(data, False)
    candidate_output = parent(data, True)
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
            "experiment": "E849 mixed512 residual-selected sparse RR",
            "source_hash": observed,
            "checks": checks,
            "decision": "NO_GO_CORRECTNESS",
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return

    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(PAIRS):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for is_candidate in order:
            name = "candidate" if is_candidate else "production"
            row[name] = elapsed(lambda c=is_candidate: parent(data, c))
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
        "experiment": "E849 mixed512 residual-selected sparse RR",
        "source_hash": observed,
        "checks": checks,
        "timing": timing,
        "decision": (
            "GO" if timing["paired_saving_median_ms"] >= 1.0
            and timing["wins"] >= 15 else "NO_GO_PARENT_BELOW_1MS"
        ),
    }
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
