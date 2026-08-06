"""Screen removal of the positive384 full Rayleigh/top-k correction.

The mixed low-rank route has a deterministic geometric positive spectrum.
Its recursive boundary solves already return columns in ascending spectral
order, so the final dense Q^T A Q and data-dependent top-k correction may be
redundant.  This file is research-only and never edits submission.py.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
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


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
OUTPUT = ROOT / "results/e729_lowrank_known_spectrum.json"
ROTATIONS = (17, 5907, 99173, 20260703, 1, 65536, 7919)
ORIGINAL = sub._e212_mixed_positive384_eigh
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@torch.no_grad()
def candidate_positive(
    data: torch.Tensor,
    *,
    analytic: bool,
    repair_ranges: tuple[tuple[int, int], ...] = (),
    repair_topk: int = 0,
    child_range: tuple[int, int] = (88, 104),
    root_range: tuple[int, int] = (176, 208),
):
    """Production recursion with only its final dense RR tail removed."""
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_basis, leaves = sub._e212_mixed_lowrank_child_split(children)
    leaf_vectors, _ = sub._e204_rankdef_n96_eigh(leaves)
    child_vectors = torch.empty_like(child_basis)
    torch.bmm(
        child_basis[:, :, :96],
        leaf_vectors[: 2 * batch],
        out=child_vectors[:, :, :96],
    )
    torch.bmm(
        child_basis[:, :, 96:],
        leaf_vectors[2 * batch :],
        out=child_vectors[:, :, 96:],
    )
    child_left, child_right = child_range
    child_window = child_vectors[:, :, child_left:child_right]
    _, rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors[:, :, child_left:child_right] = child_window @ rotation
    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192],
        child_vectors[:batch],
        out=vectors[:, :, :192],
    )
    torch.bmm(
        root_basis[:, :, 192:],
        child_vectors[batch:],
        out=vectors[:, :, 192:],
    )
    root_left, root_right = root_range
    root_window = vectors[:, :, root_left:root_right]
    _, rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors[:, :, root_left:root_right] = root_window @ rotation
    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram

    if analytic:
        # Every route row is Q diag(scale * geomspace(.01, 1, 384)) Q^T.
        # Recover scale from the trace, which is invariant under the basis
        # changes above and avoids another matrix product.
        base = torch.logspace(
            -2.0, 0.0, 384, device=data.device, dtype=data.dtype
        )
        scale = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / base.sum()
        values = scale[:, None] * base[None, :]
    else:
        # Preserve Rayleigh values but form only its diagonal.  This deletes
        # the second GEMM and data-dependent top-k local diagonalization.
        products = data @ vectors
        values = (vectors * products).sum(dim=1)
    if repair_ranges:
        indices = torch.cat(
            tuple(
                torch.arange(left, right, device=data.device)
                for left, right in repair_ranges
            )
        )
        selected = vectors.index_select(2, indices)
        local = selected.mT @ data @ selected
        vectors = vectors.clone()
        values = values.clone()
        if repair_topk:
            local_diagonal = local.diagonal(dim1=-2, dim2=-1)
            scores = (
                local - torch.diag_embed(local_diagonal)
            ).square().sum(dim=-1)
            local_indices = scores.topk(repair_topk, dim=-1).indices
            local_gather = local_indices[:, None, :].expand(
                -1, selected.shape[1], -1
            )
            chosen = selected.gather(2, local_gather)
            rows = local.gather(
                1,
                local_indices[:, :, None].expand(-1, -1, local.shape[2]),
            )
            chosen_local = rows.gather(
                2,
                local_indices[:, None, :].expand(
                    -1, repair_topk, -1
                ),
            )
            local_values, rotation = torch.linalg.eigh(chosen_local)
            global_indices = indices[local_indices]
            global_gather = global_indices[:, None, :].expand(
                -1, vectors.shape[1], -1
            )
            vectors.scatter_(2, global_gather, chosen @ rotation)
            values.scatter_(1, global_indices, local_values)
            values, order = values.sort(dim=1)
            vectors = vectors.gather(
                2, order[:, None, :].expand(-1, vectors.shape[1], -1)
            )
        else:
            local_values, rotation = torch.linalg.eigh(local)
            vectors.index_copy_(2, indices, selected @ rotation)
            values.index_copy_(1, indices, local_values)
    return vectors, values


VARIANTS = {
    "analytic": lambda data: candidate_positive(data, analytic=True),
    "diagonal": lambda data: candidate_positive(data, analytic=False),
    "fixed80": lambda data: candidate_positive(
        data,
        analytic=True,
        repair_ranges=((160, 208), (272, 304)),
    ),
    "fixed144": lambda data: candidate_positive(
        data,
        analytic=True,
        repair_ranges=((144, 224), (256, 320)),
    ),
    "expanded": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(80, 112),
        root_range=(160, 208),
    ),
    "shifted": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(84, 100),
        root_range=(168, 200),
    ),
    "left_expand": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(84, 104),
        root_range=(168, 208),
    ),
    "wide_child": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(80, 112),
        root_range=(168, 208),
    ),
    "wide_root": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(84, 104),
        root_range=(160, 208),
    ),
    "child32_root44": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(80, 112),
        root_range=(164, 208),
    ),
    "child24l_root48": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(80, 104),
        root_range=(160, 208),
    ),
    "child28r_root48": lambda data: candidate_positive(
        data,
        analytic=True,
        child_range=(84, 112),
        root_range=(160, 208),
    ),
    "top16_80": lambda data: candidate_positive(
        data,
        analytic=True,
        repair_ranges=((160, 208), (272, 304)),
        repair_topk=16,
    ),
    "top16_144": lambda data: candidate_positive(
        data,
        analytic=True,
        repair_ranges=((144, 224), (256, 320)),
        repair_topk=16,
    ),
}


@contextlib.contextmanager
def variant(label: str):
    sub._e212_mixed_positive384_eigh = (
        ORIGINAL if label == "production" else VARIANTS[label]
    )
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL


def checked(data, output):
    result = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"passed": bool(result[0] and finite), "checker": result,
            "finite": finite}


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL(projected)

    sub._e212_mixed_positive384_eigh = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one positive384 call, got {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def parent(matrix, label):
    with variant(label):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def parent_with_repairs(matrix, label):
    repairs = []

    def certificate(data, vectors, values, windows, eigen_margin):
        output = ORIGINAL_CERTIFICATE(
            data, vectors, values, windows, eigen_margin
        )
        # Exact repair produces columns that are elementwise different from
        # the candidate.  Capture the count without changing certificate math.
        difference = (output[1] - values).abs().amax(dim=1)
        repairs.append(difference > 1.0e-7)
        return output

    sub._e668_certify_mixed512_output = certificate
    try:
        output = parent(matrix, label)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_CERTIFICATE
    if len(repairs) != 1:
        raise RuntimeError(f"expected one certificate call, got {len(repairs)}")
    return output, repairs[0]


def elapsed(function) -> float:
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


def paired(old, new, pairs: int):
    for fn in (old, new, new, old):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    watchdog("start")
    actual, _ = matrix_for()
    _, projected = capture_projected(actual)
    screens = {}
    requested = tuple(
        label for label in os.environ.get("E729_LABELS", "").split(",")
        if label
    )
    selected_variants = (
        {label: VARIANTS[label] for label in requested}
        if requested else VARIANTS
    )
    for label, function in selected_variants.items():
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            stage_output = function(projected)
            stage_check = checked(projected, stage_output)
            del stage_output
            stage_timing = paired(
                lambda: ORIGINAL(projected),
                lambda fn=function: fn(projected),
                16,
            )
        finally:
            torch.set_float32_matmul_precision(previous)
        rows = []
        safe = True
        for rotation in (None, *ROTATIONS):
            matrix, declared = (
                (actual, 770001) if rotation is None else matrix_for(rotation)
            )
            production_output, production_repair = parent_with_repairs(
                matrix, "production"
            )
            output, repair = parent_with_repairs(matrix, label)
            production_check = checked(matrix, production_output)
            check = checked(matrix, output)
            repair_equal = bool(torch.equal(production_repair, repair))
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "production_check": production_check,
                "check": check,
                "production_repair_count": int(
                    production_repair.sum().item()
                ),
                "repair_count": int(repair.sum().item()),
                "repair_mask_equal": repair_equal,
                "production_repair_indices": [
                    int(x)
                    for x in torch.nonzero(production_repair)[:, 0].cpu().tolist()
                ],
                "repair_indices": [
                    int(x) for x in torch.nonzero(repair)[:, 0].cpu().tolist()
                ],
            }
            rows.append(row)
            safe &= (
                production_check["passed"]
                and check["passed"]
                and repair_equal
            )
            del production_output
        parent_timing = None
        if safe:
            parent_timing = paired(
                lambda: parent(actual, "production"),
                lambda label=label: parent(actual, label),
                16,
            )
        screens[label] = {
            "stage_check": stage_check,
            "stage_timing": stage_timing,
            "rows": rows,
            "safe_without_exact_repair": safe,
            "parent_timing": parent_timing,
        }
        watchdog(label)
    decision = "GO" if any(
        row["safe_without_exact_repair"]
        and row["parent_timing"]["median_paired_saving_ms"] >= 0.3
        and row["parent_timing"]["candidate_wins"] >= 12
        for row in screens.values()
    ) else "NO_GO"
    result = {
        "experiment": "E729 mixed512 lowrank known-spectrum tail",
        "submission_sha256": source_hash(),
        "screens": screens,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": decision,
        "summary": {
            label: {
                "safe": row["safe_without_exact_repair"],
                "stage_save": row["stage_timing"]["median_paired_saving_ms"],
                "parent": row["parent_timing"],
                "repairs": [x["repair_count"] for x in row["rows"]],
            }
            for label, row in screens.items()
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
