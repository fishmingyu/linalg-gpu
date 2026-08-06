"""E834 full-parent validation of the corrected E833 entry-sharded Gram.

This loads the frozen E813 source through ``e834_final_panel_audit`` so a
concurrent candidate in the shared ``submission.py`` cannot contaminate the
result.  The only harness change from E833 is the correct final-panel QR slice.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import _combine
from reference import check_implementation, generate_input
from research import e834_final_panel_audit as audit
from research import e822_cluster_resident_gram_t32 as base
from research import e822_cluster4_exact31_parent as parent
from research import e822_standalone_cluster_gram_t32 as standalone
from research import e833_cluster_entry_sharded_gram as e833
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


sub = audit.sub
OUTPUT = ROOT / "results/e834_corrected_entry_shard_parent.json"
PAIRS = 20
ROTATIONS = (17, 5907, 99173, 20260703, 42424242, 314159265)


def corrected_reconstruct(qr: torch.Tensor, active_start: int):
    panel_start = active_start - base.BLOCK
    return audit.reconstruct(qr, panel_start, active_start)


@contextlib.contextmanager
def candidate_context(kernel):
    old_kernels = standalone.kernels
    old_shared = standalone.SHARED_BYTES
    old_reconstruct = base.reconstruct_final_v
    old_exact = sub._e549_owned_exact1024
    standalone.kernels = lambda: {e833.CLUSTER: kernel}
    standalone.SHARED_BYTES = e833.SHARED_BYTES
    base.reconstruct_final_v = corrected_reconstruct
    parent.CLUSTER = e833.CLUSTER
    sub._e549_owned_exact1024 = parent.candidate_exact
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = old_exact
        base.reconstruct_final_v = old_reconstruct
        standalone.SHARED_BYTES = old_shared
        standalone.kernels = old_kernels


@torch.no_grad()
def candidate_exact(kernel, data):
    with candidate_context(kernel):
        return parent.candidate_exact(data)


@torch.no_grad()
def candidate_parent(kernel, data):
    with candidate_context(kernel):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(start.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def paired(production_fn, candidate_fn):
    production_fn(); candidate_fn(); candidate_fn(); production_fn()
    torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(PAIRS):
        order = ((False, production_fn), (True, candidate_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for is_candidate, function in order:
            row[is_candidate] = elapsed(function)
        production.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
        print(
            f"pair={index + 1:02d}/{PAIRS} "
            f"old={production[-1]:.6f} new={candidate[-1]:.6f} "
            f"saving={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": production,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    kernel = e833.compile_kernel()
    data = generate_input(60, base.N, 2, base.EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, base.N, base.EFFECTIVE_SEED)
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()

    production_exact = sub._e549_owned_exact1024(exact)
    output_exact = candidate_exact(kernel, exact)
    output_parent = candidate_parent(kernel, data)
    checks = {
        "production_exact31": list(
            check_implementation(exact, production_exact)
        ),
        "candidate_exact31": list(check_implementation(exact, output_exact)),
        "candidate_parent60": list(check_implementation(data, output_parent)),
        "rotations": [],
    }
    print(json.dumps(checks, indent=2), flush=True)
    if checks["candidate_exact31"][0] and checks["candidate_parent60"][0]:
        for rotation in ROTATIONS:
            declared = _combine(base.DECLARED_SEED, rotation)
            effective = benchmark_input_seed(declared)
            rotated = generate_input(60, base.N, 2, effective, "mixed")
            rotated_output = candidate_parent(kernel, rotated)
            checked = list(check_implementation(rotated, rotated_output))
            checks["rotations"].append(
                {
                    "rotation": rotation,
                    "declared_seed": declared,
                    "effective_seed": effective,
                    "checker": checked,
                }
            )
            print(
                f"rotation={rotation} checker={checked}", flush=True
            )
            if not checked[0]:
                break

    timing = None
    if (
        checks["candidate_exact31"][0]
        and checks["candidate_parent60"][0]
        and len(checks["rotations"]) == len(ROTATIONS)
        and all(item["checker"][0] for item in checks["rotations"])
    ):
        timing = paired(
            lambda: sub.custom_kernel(data),
            lambda: candidate_parent(kernel, data),
        )

    result = {
        "experiment": "E834 corrected E833 full-parent validation",
        "snapshot_sha256": base.EXPECTED_HASH,
        "checks": checks,
        "timing": timing,
        "decision": "GO"
        if timing is not None
        and timing["paired_saving_median_ms"] > 0.0
        and timing["wins"] >= 15
        else "NO_GO",
        "shared_submission_sha256_ignored": base.source_hash(),
        "frozen_submission_sha256": audit.hashlib.sha256(
            audit.FROZEN.read_bytes()
        ).hexdigest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
