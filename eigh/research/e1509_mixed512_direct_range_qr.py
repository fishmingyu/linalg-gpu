"""E1509: replace lowrank512's null-projector powers by one active-384 QR.

The routed rankdef/nearrank matrices have numerical rank 384.  Their first
384 columns generically span the positive eigenspace, so a stable complete QR
can produce both the positive basis and its null complement directly.  This
tests a mathematical DAG reduction, not a local kernel retile.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1509_mixed512_direct_range_qr.json"
ORIGINAL = sub._e212_mixed_lowrank512


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


POWER_STEPS = 0


@torch.no_grad()
def candidate(data: torch.Tensor, power_steps: int | None = None):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        rank = 384
        if power_steps is None:
            power_steps = POWER_STEPS
        seed = data[:, :, :rank].contiguous()
        for _ in range(power_steps):
            seed = data @ seed
        basis = sub.mixed_qr_active(
            seed.contiguous(), complete=True, module=None
        )
        positive = basis[:, :, :rank]
        null = basis[:, :, rank:]
        projected = positive.mT @ data @ positive
        rotation, positive_values = sub._e212_mixed_positive384_eigh(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat((data.new_zeros((batch, n - rank)), positive_values), dim=1)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def configured(enabled: bool, capture=None):
    if capture is None:
        sub._e212_mixed_lowrank512 = candidate if enabled else ORIGINAL
    else:
        def wrapped(data):
            capture.append(data.detach().clone())
            return ORIGINAL(data)
        sub._e212_mixed_lowrank512 = wrapped
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


@torch.no_grad()
def parent(data, enabled: bool):
    with configured(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_lowrank(data):
    values = []
    with configured(False, capture=values):
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    if len(values) != 1:
        raise RuntimeError(len(values))
    return values[0]


@torch.no_grad()
def main():
    global POWER_STEPS
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    lowrank = capture_lowrank(data)
    old = ORIGINAL(lowrank)
    variants = {}
    for power_steps in (0, 1, 2):
        new = candidate(lowrank, power_steps)
        stage_check = check_implementation(lowrank, new)
        row = {
            "shape": list(lowrank.shape),
            "checker": list(stage_check),
            "q_max_abs": float((old[0] - new[0]).abs().amax()),
            "l_max_abs": float((old[1] - new[1]).abs().amax()),
        }
        if stage_check[0]:
            row["timing"] = paired(
                lambda: ORIGINAL(lowrank),
                lambda power_steps=power_steps: candidate(lowrank, power_steps),
                24,
            )
        variants[str(power_steps)] = row
        print("variant", power_steps, json.dumps(row, indent=2), flush=True)
        del new
    passing = [
        (int(key), row) for key, row in variants.items() if row["checker"][0]
    ]
    selected = min(
        passing,
        key=lambda item: item[1]["timing"]["candidate_median_ms"],
        default=None,
    )
    if selected is not None:
        POWER_STEPS, stage = selected
        stage_check = stage["checker"]
    else:
        stage = variants["0"]
        stage_check = stage["checker"]
    parents = {}
    if stage_check[0]:
        old_parent = parent(data, False)
        new_parent = parent(data, True)
        parent_check = check_implementation(data, new_parent)
        parents["mixed512"] = {
            "checker": list(parent_check),
            "q_max_abs": float((old_parent[0] - new_parent[0]).abs().amax()),
            "l_max_abs": float((old_parent[1] - new_parent[1]).abs().amax()),
        }
        if parent_check[0]:
            parents["mixed512"]["timing"] = paired(
                lambda: parent(data, False), lambda: parent(data, True), 32
            )
        print("parent", json.dumps(parents, indent=2), flush=True)
    result = {
        "experiment": "E1509 mixed512 direct range active384 QR",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "selected_power_steps": POWER_STEPS if selected is not None else None,
        "stage": stage,
        "parents": parents,
        "decision": "PROMOTE" if (
            stage_check[0]
            and parents.get("mixed512", {}).get("checker", [False])[0]
            and parents["mixed512"].get("timing", {}).get(
                "paired_saving_median_ms", 0.0
            ) >= 0.35
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
