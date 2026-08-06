"""E1418: measure median estimators in eigenvalue-rank error units."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e1393_exact31_dense_owned_refresh as screen


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1418_slq_median_rank_error.json"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def rank_errors(values, centers):
    ranks = (values < centers[:, None]).sum(dim=-1)
    errors = (ranks - values.shape[-1] // 2).cpu().tolist()
    return {
        "errors": [int(x) for x in errors],
        "max_abs": max(abs(int(x)) for x in errors),
        "mean_abs": statistics.mean(abs(int(x)) for x in errors),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    selected = [i for i, p in enumerate(profiles)
                if p in ("psd", "rankdef", "nearrank", "spectrum")]
    data = exact.index_select(
        0, torch.tensor(selected, device=exact.device)
    ).contiguous()
    labels = [profiles[i] for i in selected]
    values = torch.linalg.eigvalsh(data)
    rows = []
    configurations = (
        ("fused3", None, None),
        ("slq8p4", 8, 4),
        ("slq16p4", 16, 4),
        ("slq24p8", 24, 8),
        ("slq32p8", 32, 8),
    )
    for label, steps, probes in configurations:
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        if steps is None:
            centers = sub._e189_fused_n1024_lanczos3(data)[0]
        else:
            centers = sub.stochastic_lanczos_stats(
                data, steps=steps, probes=probes
            )[0]
        end.record(); end.synchronize()
        row = {
            "estimator": label,
            "time_ms": float(begin.elapsed_time(end)),
            "overall": rank_errors(values, centers),
            "profiles": {},
        }
        for profile in sorted(set(labels)):
            indices = torch.tensor(
                [i for i, p in enumerate(labels) if p == profile],
                device=data.device,
            )
            row["profiles"][profile] = rank_errors(
                values.index_select(0, indices),
                centers.index_select(0, indices),
            )
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1418 SLQ median rank error",
        "submission_sha256": EXPECTED,
        "profiles": labels,
        "estimators": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
