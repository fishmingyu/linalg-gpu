"""E944: two-probe finite-residual certificate for the dense512 route."""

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
RESULT = ROOT / "results/e944_dense512_two_probe_certificate_67e0bdee.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)
THRESHOLD = 1.0e-2
ORIGINAL = sub._e083_dense512


@torch.no_grad()
def probe_score(data, vectors, values):
    probes = sub._rademacher_probes(512, 2, data.device)
    rhs = probes[None].expand(data.shape[0], -1, -1)
    packed_q_rhs = torch.cat(
        (rhs, values[:, :, None] * rhs), dim=2
    )
    q_products = vectors @ packed_q_rhs
    q_probe = q_products[:, :, :2]
    q_scaled = q_products[:, :, 2:]
    packed_a_rhs = torch.cat((rhs, q_probe), dim=2)
    a_products = data @ packed_a_rhs
    source = a_products[:, :, :2]
    residual = a_products[:, :, 2:] - q_scaled
    return (
        residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )


@torch.no_grad()
def candidate_dense(data):
    vectors, values = ORIGINAL(data)
    score = probe_score(data, vectors, values)
    risk = (~torch.isfinite(score)) | (score > THRESHOLD)
    if not bool(risk.any().item()):
        return vectors, values
    safe_vectors, safe_values = sub._e083_dense512_impl(
        data[risk].contiguous(), safe_split=True
    )
    still_bad = probe_score(data[risk], safe_vectors, safe_values) > THRESHOLD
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
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        savings.append(local["baseline"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_candidate_overhead_ms": [-x for x in savings],
        "median_candidate_overhead_ms": -statistics.median(savings),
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
        score = probe_score(data, *baseline)
        candidate = parent(data, True)
        torch.cuda.synchronize()
        baseline_check = list(check_implementation(data, baseline))
        candidate_check = list(check_implementation(data, candidate))
        risk = score > THRESHOLD
        row = {
            "rotation": rotation,
            "baseline_checker": baseline_check,
            "candidate_checker": candidate_check,
            "risk_count": int(risk.sum()),
            "risk_indices": [int(x) for x in risk.nonzero().flatten().cpu()],
            "score_max": float(score.max()),
            "score_median": float(score.median()),
            "score_q99": float(torch.quantile(score, 0.99)),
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
        "experiment": "E944 dense512 two-probe residual certificate",
        "submission_sha256": digest,
        "threshold": THRESHOLD,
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
