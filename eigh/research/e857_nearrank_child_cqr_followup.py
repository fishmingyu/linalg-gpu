"""E857 rotations-first follow-up for conservative child CQR skips."""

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


OUTPUT = ROOT / "results/e857_nearrank_child_cqr_followup_d7692a21.json"
LOG = ROOT / "results/e857_nearrank_child_cqr_followup_d7692a21.log"
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891)


@torch.no_grad()
def rotation_audit(label: str):
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770005, rotation)
        data = exp.matrix(declared)
        prod_out, prod_fb, _ = exp.audit_parent(data, "production")
        cand_out, cand_fb, _ = exp.audit_parent(data, label)
        prod_cert = exp.certificate_scores(
            data, exp.raw_call(data, "production")
        )
        cand_cert = exp.certificate_scores(data, exp.raw_call(data, label))
        rows.append(
            {
                "rotation": rotation,
                "production_checker": list(
                    check_implementation(data, prod_out)
                ),
                "candidate_checker": list(
                    check_implementation(data, cand_out)
                ),
                "production_fallbacks": prod_fb,
                "candidate_fallbacks": cand_fb,
                "fallback_parity": prod_fb == cand_fb,
                "production_certificate": prod_cert,
                "candidate_certificate": cand_cert,
                "certificate_parity": (
                    prod_cert["unsafe_rows"] == cand_cert["unsafe_rows"]
                ),
            }
        )
        del data, prod_out, cand_out
    safe = all(
        row["candidate_checker"][0]
        and row["fallback_parity"]
        and row["certificate_parity"]
        for row in rows
    )
    return rows, safe


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    start = exp.environment("followup_start")
    audits = {}
    selected = None
    # Prefer the later intermediate checkpoint: its base screen is the
    # fastest single deletion.  Fall back to the first checkpoint, then the
    # non-adjacent pair only if every rotation retains exact masks.
    for label in ("skip3", "skip0", "skip02"):
        rows, safe = rotation_audit(label)
        audits[label] = {"rotations": rows, "safe": safe}
        if safe:
            selected = label
            break
    data = exp.matrix()
    parent = exp.paired(data, selected, 16) if selected else None
    result = {
        "experiment": "E857 conservative child CQR rotation follow-up",
        "measurement_hash": exp.EXPECTED_HASH,
        "environment_start": start,
        "audits": audits,
        "selected": selected,
        "parent": parent,
        "gate_ms": 0.75,
        "decision": (
            "GO"
            if selected is not None
            and parent is not None
            and parent["median_paired_saving_ms"] >= 0.75
            else "NO_GO"
        ),
        "production_modified": False,
        "environment_finish": exp.environment("followup_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"selected={selected}",
        f"parent={parent}",
        f"decision={result['decision']}",
    ]
    for label, audit in audits.items():
        lines.append(f"{label} safe={audit['safe']}")
        for row in audit["rotations"]:
            lines.append(
                f"  rotation={row['rotation']} checker={row['candidate_checker'][0]} "
                f"fallback={row['production_fallbacks']}->{row['candidate_fallbacks']} "
                f"cert={row['production_certificate']['unsafe_rows']}->"
                f"{row['candidate_certificate']['unsafe_rows']}"
            )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
