"""E834: audit E833 against production with the final-panel slice fixed.

The earlier E822/E833 harness reconstructed the 32-row final panel from
``qr_output[..., 992:1024]`` although the QR kernel writes that panel at
columns ``960:992``.  This script advances production and E833 states in
lockstep and reports the first bitwise divergence without touching
``submission.py``.
"""

from __future__ import annotations

import json
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The shared production file may contain an uncommitted candidate from another
# agent.  Load the frozen E813 artifact under the canonical module name so all
# imported research helpers bind to exactly the same source without mutating
# the shared file.
FROZEN = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
SPEC = importlib.util.spec_from_file_location("submission", FROZEN)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load frozen source: {FROZEN}")
sub = importlib.util.module_from_spec(SPEC)
sys.modules["submission"] = sub
SPEC.loader.exec_module(sub)

import reference as ref
from reference import generate_input
from research import e822_cluster_resident_gram_t32 as base
from research import e833_cluster_entry_sharded_gram as e833
from research.tmp_mixed1024_owned import mixed_labels


OUTPUT = ROOT / "results/e834_final_panel_audit.json"


def delta(left: torch.Tensor, right: torch.Tensor) -> dict:
    difference = (left - right).abs()
    return {
        "bitwise": bool(torch.equal(left, right)),
        "different_elements": int((left != right).sum().item()),
        "max_abs": float(difference.max().item()),
    }


def allocate(batch: int):
    return {
        "reduced": None,
        "qr": torch.empty(
            (batch, base.N, base.N), device="cuda", dtype=torch.float32
        ),
        "tau": torch.empty(
            (batch, base.N), device="cuda", dtype=torch.float32
        ),
    }


def reconstruct(qr: torch.Tensor, panel_start: int, active_start: int):
    factored = qr[
        :, active_start:, panel_start : panel_start + base.BLOCK
    ]
    identity = torch.eye(
        base.BLOCK, device=qr.device, dtype=torch.float32
    ).expand(qr.shape[0], -1, -1)
    return (torch.tril(factored, diagonal=-1) + identity).mT.contiguous().mT


@torch.no_grad()
def main():
    frozen_hash = hashlib.sha256(FROZEN.read_bytes()).hexdigest()
    if frozen_hash != base.EXPECTED_HASH:
        raise RuntimeError(f"frozen source drift: {frozen_hash}")
    kernel = e833.compile_kernel()
    data = generate_input(60, base.N, 2, base.EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, base.N, base.EFFECTIVE_SEED)
    _, _, _, exact_mask = base.route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(ref._MIXED_PROFILES).index("band")
    dense = exact[exact_labels != band_id].contiguous()

    production = allocate(dense.shape[0])
    candidate = allocate(dense.shape[0])
    production["reduced"] = dense.clone()
    candidate["reduced"] = dense.clone()
    panels = []
    first_divergence = None

    for panel_id, panel_start in enumerate(
        range(0, base.N - base.BLOCK, base.BLOCK)
    ):
        active_start = panel_start + base.BLOCK
        rows = base.N - active_start
        row = {"panel_id": panel_id, "rows": rows}
        panel_values = {}
        for name, state in (
            ("production", production),
            ("candidate", candidate),
        ):
            v32 = torch.empty(
                (dense.shape[0], base.BLOCK, rows),
                device="cuda",
                dtype=torch.float32,
            ).transpose(1, 2)
            v16 = torch.empty(
                (dense.shape[0], base.BLOCK, rows),
                device="cuda",
                dtype=torch.float16,
            ).transpose(1, 2)
            sub._panel_kernels(base.N)[panel_id].launch(
                grid=(dense.shape[0] * 2, 1, 1),
                block=(128, 1, 1),
                shared_mem=base.panel_shared_bytes(rows, False),
                args=(
                    state["reduced"][
                        :, active_start:, panel_start : panel_start + base.BLOCK
                    ],
                    state["qr"][
                        :, active_start:, panel_start : panel_start + base.BLOCK
                    ],
                    state["tau"][
                        :, panel_start : panel_start + base.BLOCK
                    ],
                    v32,
                    v16,
                ),
            )
            if rows == base.BLOCK:
                v32 = reconstruct(state["qr"], panel_start, active_start)
            triangular = torch.empty(
                (dense.shape[0], base.BLOCK, base.BLOCK),
                device="cuda",
                dtype=torch.float32,
            )
            if name == "production":
                sub._e197_fused_gram_t32_kernel().launch(
                    grid=(dense.shape[0], 1, 1),
                    block=(512, 1, 1),
                    shared_mem=(2 * 32 * 32 + 16 * 16) * 4,
                    args=(
                        v32,
                        state["tau"][
                            :, panel_start : panel_start + base.BLOCK
                        ],
                        triangular,
                        rows,
                        base.N,
                    ),
                )
            else:
                kernel.launch(
                    grid=(dense.shape[0] * e833.CLUSTER, 1, 1),
                    block=(512, 1, 1),
                    shared_mem=e833.SHARED_BYTES,
                    args=(
                        v32,
                        state["tau"][
                            :, panel_start : panel_start + base.BLOCK
                        ],
                        triangular,
                        rows,
                        base.N,
                    ),
                )
            panel_values[name] = (v32, triangular)

        torch.cuda.synchronize()
        row["input"] = delta(production["reduced"], candidate["reduced"])
        row["tau"] = delta(
            production["tau"][:, panel_start : panel_start + base.BLOCK],
            candidate["tau"][:, panel_start : panel_start + base.BLOCK],
        )
        row["v32"] = delta(
            panel_values["production"][0], panel_values["candidate"][0]
        )
        row["triangular"] = delta(
            panel_values["production"][1], panel_values["candidate"][1]
        )
        for name, state in (
            ("production", production),
            ("candidate", candidate),
        ):
            v32, triangular = panel_values[name]
            state["reduced"] = sub._e549_symmetric_compact_block_update(
                state["reduced"],
                v32,
                triangular,
                active_start=active_start,
                precision="tf32",
            )
        torch.cuda.synchronize()
        row["output"] = delta(
            production["reduced"], candidate["reduced"]
        )
        panels.append(row)
        if first_divergence is None and not all(
            item["bitwise"] for key, item in row.items()
            if key not in ("panel_id", "rows")
        ):
            first_divergence = panel_id
        print(json.dumps(row, sort_keys=True), flush=True)

    result = {
        "experiment": "E834 corrected-final-panel lockstep audit",
        "snapshot_sha256": base.EXPECTED_HASH,
        "dense_count": dense.shape[0],
        "first_divergence": first_divergence,
        "all_bitwise": first_divergence is None,
        "panels": panels,
        "submission_modified": False,
        "frozen_submission_sha256_at_finish": hashlib.sha256(
            FROZEN.read_bytes()
        ).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
