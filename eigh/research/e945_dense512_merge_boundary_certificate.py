"""E945: deterministic residual certificate at dense512's merge boundary."""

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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "67e0bdeefdc720f910ae4371beddbc364d667a445deb4f4048957bf7eaf19d2c"
RESULT = ROOT / "results/e945_dense512_merge_boundary_certificate_67e0bdee.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
ORIGINAL = sub._e083_dense512
LIMIT = 0.975 * 200.0 * 512.0 * torch.finfo(torch.float32).eps


@torch.no_grad()
def boundary_score(data, vectors, values):
    # The n192 null/tail frame is inserted after 160 negative top eigenvalues;
    # the risky positive-top splice begins at column 352.  Eight columns cover
    # every observed finite-residual collapse without a full A@Q certificate.
    selected = vectors[:, :, 352:360]
    selected_values = values[:, 352:360]
    residual = data @ selected - selected * selected_values[:, None, :]
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    return residual.abs().sum(dim=1).amax(dim=1) / matrix_scale


@torch.no_grad()
def candidate_dense(data):
    vectors, values = ORIGINAL(data)
    score = boundary_score(data, vectors, values)
    risk = (~torch.isfinite(score)) | (score > LIMIT)
    if not bool(risk.any().item()):
        return vectors, values
    safe_vectors, safe_values = sub._e083_dense512_impl(
        data[risk].contiguous(), safe_split=True
    )
    still_bad = boundary_score(
        data[risk], safe_vectors, safe_values
    ) > LIMIT
    if bool(still_bad.any().item()):
        exact_values, exact_vectors = torch.linalg.eigh(
            data[risk][still_bad].contiguous()
        )
        safe_vectors = safe_vectors.clone()
        safe_values = safe_values.clone()
        safe_vectors[still_bad] = exact_vectors
        safe_values[still_bad] = exact_values
    vectors = vectors.clone()
    values = values.clone()
    vectors[risk] = safe_vectors
    values[risk] = safe_values
    return vectors, values


@contextmanager
def patched(candidate):
    sub._e083_dense512 = candidate_dense if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs=24):
    samples = {"baseline": [], "candidate": []}
    overheads = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        overheads.append(local["candidate"] - local["baseline"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_overheads_ms": overheads,
        "median_paired_overhead_ms": statistics.median(overheads),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in (None, *ROTATIONS):
        declared = 1029 if rotation is None else _combine(1029, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "dense"
        )
        baseline = parent(data, False)
        score = boundary_score(data, *baseline)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        baseline_check = list(check_implementation(data, baseline))
        candidate_check = list(check_implementation(data, candidate))
        risk = score > LIMIT
        row = {
            "rotation": rotation,
            "baseline_checker": baseline_check,
            "candidate_checker": candidate_check,
            "risk_count": int(risk.sum()),
            "risk_indices": [int(x) for x in risk.nonzero().flatten().cpu()],
            "score_max": float(score.max()),
            "score_median": float(score.median()),
            "score_q999": float(torch.quantile(score, 0.999)),
        }
        rows.append(row)
        print(
            f"rotation={rotation} base={baseline_check[0]} "
            f"candidate={candidate_check[0]} risk={row['risk_count']} "
            f"max={row['score_max']:.6g}",
            flush=True,
        )
        if not candidate_check[0]:
            break

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E945 dense512 merge-boundary residual certificate",
        "submission_sha256": digest,
        "limit": LIMIT,
        "window": [352, 360],
        "rows": rows,
        "all_candidate_safe": len(rows) == len(ROTATIONS) + 1 and all(
            row["candidate_checker"][0] for row in rows
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
