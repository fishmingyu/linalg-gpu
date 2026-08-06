"""Current-hash synchronization bound for adjacent-two-column B32 lookahead.

The exact two-column component prototype shows arithmetic headroom when
reflectors are free.  A real lookahead must, however, publish/consume local
tile readiness across a cluster.  The existing rank0-producer/three-consumer
cluster4 pipeline is a strictly simpler dependency graph: it needs one-block
lookahead inside a column, while the adjacent-column graph needs two updated
predecessor tiles before producing the next shifted reflector.  If this
simpler graph cannot beat production, the stricter p2 graph has no credible
0.5-ms stage path without changing association or losing locality.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import b200_e549_adjacent2_lookahead as p2
from research import b200_band32_dsm_pipeline as dsm
from utils import clear_l2_cache


RESULT_PATH = ROOT / "results/b200_e549_adjacent2_sync_bound.json"
PAIRS = 24


def difference(left, right):
    return {
        "tridiagonal_bitwise_equal": bool(torch.equal(left[0], right[0])),
        "reflectors_bitwise_equal": bool(torch.equal(left[1], right[1])),
        "tridiagonal_max_abs": float((left[0] - right[0]).abs().amax().item()),
        "reflectors_max_abs": float((left[1] - right[1]).abs().amax().item()),
    }


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(production, candidate):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(PAIRS):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={pair + 1:02d}/{PAIRS} "
            f"prod={row['production']:.6f} cand={row['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "pairs": PAIRS,
    }


@torch.no_grad()
def main():
    environment = p2.assert_environment()
    band, counts = p2.actual_common_band()
    production = sub._e549_band32_to_tridiagonal_n1024(band)
    candidate = dsm.pipeline_chase(band)
    torch.cuda.synchronize()
    bitwise = difference(production, candidate)
    timing = paired(
        lambda: sub._e549_band32_to_tridiagonal_n1024(band),
        lambda: dsm.pipeline_chase(band),
    )
    # The p2 graph can overlap only on every first->second column boundary,
    # half as often as this already-simpler every-column pipeline.  Halving
    # the observed full-stage delta is generous because p2 additionally waits
    # for U(c,k-1) and U(c,k), not just one producer publication.
    generous_p2_projection = 0.5 * timing["median_paired_saving_ms"]
    result = {
        "experiment": "B200 E549 adjacent2 synchronization lower bound",
        "submission_sha256": p2.EXPECTED_HASH,
        "submission_modified": False,
        "environment": environment,
        "actual_counts": counts,
        "control_graph": {
            "measured": (
                "rank0 produces P(c,k+1), then remote release/local acquire "
                "allows three consumer CTAs to update U(c,k)"
            ),
            "target_is_stricter": (
                "p2 must wait for U(c,k-1) and U(c,k) before P(c+1,k), "
                "retain two blocks of lookahead, and performs such overlap "
                "on only half of output-column boundaries"
            ),
            "locality": (
                "both schedules preserve the exact 32-row reflector and "
                "neighboring diagonal/cross tile address sets"
            ),
        },
        "stage_bitwise": bitwise,
        "stage24": timing,
        "generous_adjacent2_full_stage_projection_ms": generous_p2_projection,
        "gate": {
            "simpler_control_bitwise": bool(
                bitwise["tridiagonal_bitwise_equal"]
                and bitwise["reflectors_bitwise_equal"]
            ),
            "simpler_control_saves_at_least_0_5ms": (
                timing["median_paired_saving_ms"] >= 0.5
            ),
            "generous_p2_projection_saves_at_least_0_5ms": (
                generous_p2_projection >= 0.5
            ),
        },
        "decision": (
            "CONTINUE_P2_KERNEL"
            if generous_p2_projection >= 0.5
            else "NO_GO_LOCAL_ADJACENT2_SYNC_COST"
        ),
        "submission_sha256_at_finish": p2.source_hash(),
    }
    if result["submission_sha256_at_finish"] != p2.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during sync bound")
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
