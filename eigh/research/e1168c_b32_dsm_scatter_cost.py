"""E1168c: isolate DSM chain scatter cost while retaining global consumption."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route
from research import e1168_b32_distributed_chain_dsm as experiment


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = experiment.EXPECTED
OUTPUT = ROOT / "results/e1168c_b32_dsm_scatter_cost.json"
NAME = "e1168c_b32_dsm_scatter_global_consumer"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def chain_bounds(source, after):
    markers = (
        "        // The first column of H_k is all that is needed",
        "        // Consume the shifted chain tile assembled by the previous",
    )
    starts = [source.find(marker, after) for marker in markers]
    start = min(value for value in starts if value >= 0)
    end = source.index("\n            }\n            cluster.sync();", start)
    return start, end


def source():
    candidate = experiment.candidate_source().replace(
        experiment.NAME, NAME, 1
    )
    production, _ = experiment.production_source()
    candidate_diamond = candidate.index(
        "        } else {\n            if (rank == 0) {"
    )
    production_diamond = production.index(
        "        } else {\n            if (rank == 0) {"
    )
    c0, c1 = chain_bounds(candidate, candidate_diamond)
    p0, p1 = chain_bounds(production, production_diamond)
    if "published_chain" not in candidate[c0:c1]:
        raise RuntimeError("candidate DSM chain missing")
    if "cp.async.ca.shared.global" not in production[p0:p1]:
        raise RuntimeError("production global chain missing")
    return candidate[:c0] + production[p0:p1] + candidate[c1:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    baseline = experiment.ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "reflectors": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    timing = None
    if equality["matrix"] and equality["reflectors"]:
        timing = harness.paired(
            lambda: experiment.ORIGINAL(band), lambda: chase(band), 24
        )
    result = {
        "experiment": "E1168c B32 DSM scatter cost",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
