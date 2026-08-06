"""Stable-clock final E857 q2 paired and rotation gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import _combine
from reference import check_implementation
from research import e857_nearrank_child_cqr_skip as exp
from research import e857_nearrank_skip0_quintic_combo as combo


OUTPUT = ROOT / "results/e857_nearrank_q2_stable_d7692a21.json"


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = exp.environment("q2_stable_start")
    data = exp.matrix()
    for _ in range(8):
        exp.parent_call(data, "production")
        combo.parent_call(data, "q2")
    torch.cuda.synchronize()
    parent = combo.paired(data, "q2", 24)
    rotations = []
    if parent["median_paired_saving_ms"] >= 0.75:
        for rotation in (17, 5907, 99173, 20260703, 314159, 675891):
            rotated = exp.matrix(_combine(770005, rotation))
            prod_out, prod_fb, _ = exp.audit_parent(rotated, "production")
            cand_out, cand_fb = combo.audit(rotated, "q2")
            prod_cert = exp.certificate_scores(
                rotated, exp.raw_call(rotated, "production")
            )
            cand_cert = exp.certificate_scores(
                rotated, combo.raw_call(rotated, "q2")
            )
            rotations.append({
                "rotation": rotation,
                "production_checker": list(check_implementation(rotated, prod_out)),
                "candidate_checker": list(check_implementation(rotated, cand_out)),
                "production_fallbacks": prod_fb,
                "candidate_fallbacks": cand_fb,
                "fallback_parity": prod_fb == cand_fb,
                "production_certificate": prod_cert,
                "candidate_certificate": cand_cert,
                "certificate_parity": prod_cert["unsafe_rows"] == cand_cert["unsafe_rows"],
            })
            del rotated, prod_out, cand_out
    rotations_safe = bool(rotations and all(
        row["candidate_checker"][0]
        and row["fallback_parity"]
        and row["certificate_parity"]
        for row in rotations
    ))
    result = {
        "experiment": "E857 q2 stable-clock final gate",
        "measurement_hash": exp.EXPECTED_HASH,
        "environment_start": start,
        "prewarm_rounds_per_path": 8,
        "parent": parent,
        "rotations": rotations,
        "gate_ms": 0.75,
        "decision": "GO" if parent["median_paired_saving_ms"] >= 0.75 and rotations_safe else "NO_GO",
        "production_modified": False,
        "environment_finish": exp.environment("q2_stable_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
