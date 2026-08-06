"""Audit rankdef positive384 root sign iterations 5 -> 4."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e706_rankdef_root_sign4.json"
LOG = ROOT / "results/e706_rankdef_root_sign4.log"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"hash drift at {stage}: {observed}")


def environment():
    watchdog("environment")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    if uuid != GPU3_UUID:
        raise RuntimeError(f"wrong GPU3 UUID: {uuid}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3
                and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 processes: {foreign}")
    return {
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def build_candidate():
    source = inspect.getsource(ORIGINAL_ROOT).replace(
        "def _rankdef_positive384_root_split_one_sided(",
        "def _e706_rankdef_positive384_root_sign4(", 1,
    )
    old = "    for _ in range(5):\n"
    if source.count(old) != 1:
        raise RuntimeError("rankdef root sign-loop anchor changed")
    source = source.replace(old, "    for _ in range(4):\n", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_e706_rankdef_positive384_root_sign4"]


CANDIDATE_ROOT = build_candidate()


@contextlib.contextmanager
def patched(candidate):
    sub._rankdef_positive384_root_split_one_sided = (
        CANDIDATE_ROOT if candidate else ORIGINAL_ROOT
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    ), declared


@torch.no_grad()
def positive_fallback_mask(data, vectors, values):
    probes = sub._rademacher_probes(384, 8, data.device)
    compressed_q = vectors @ probes
    compressed_ql = (vectors * values[:, None, :]) @ probes
    residual = data @ compressed_q - compressed_ql
    score = residual.square().sum(dim=1).sqrt().amax(dim=1)
    scale = values.abs().amax(dim=1).clamp_min(1.0e-20)
    return score > 6.0e-4 * scale


@torch.no_grad()
def outer_repair_mask(data, vectors, values, matrix_scale=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        windows = (
            (1, 4, -5, 6), (7, 16, -5, 6),
            (5, 8, -5, 6), (13, 16, -5, 6),
        )
        indices = torch.cat([
            torch.arange(
                max(0, numerator * n // denominator + left),
                min(n, numerator * n // denominator + right),
                device=data.device,
            )
            for numerator, denominator, left, right in windows
        ])
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        probes = sub._rademacher_probes(n, 4, data.device)
        probe_rhs = probes[None].expand(batch, -1, -1)
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :4]
        compressed_scaled = q_products[:, :, 4:]
        products = data @ torch.cat((probe_rhs, compressed, selected), dim=2)
        source_probe = products[:, :, :4]
        compressed_residual = products[:, :, 4:8] - compressed_scaled
        residual = products[:, :, 8:] - selected * selected_values[:, None, :]
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        matrix_scale = matrix_scale.clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        orthogonality_score = (
            selected.mT @ selected
            - torch.eye(selected_count, device=data.device)
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / value_scale[:, 0]
        probe_score = (
            compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
            / source_probe.square().sum(dim=1).sqrt().amax(dim=1)
            .clamp_min(1.0e-30)
        )
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 200.0 * n * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * n * eps)
            & (probe_score <= 5.0e-3)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
            & torch.isfinite(probe_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def parent_with_masks(matrix, candidate):
    positive_masks = []
    outer_masks = []

    def positive(projected):
        output = ORIGINAL_POSITIVE(projected)
        positive_masks.append(
            positive_fallback_mask(projected, output[0], output[1]).detach().clone()
        )
        return output

    def certificate(data, vectors, values, matrix_scale=None):
        outer_masks.append(
            outer_repair_mask(data, vectors, values, matrix_scale).detach().clone()
        )
        return ORIGINAL_CERTIFICATE(data, vectors, values, matrix_scale)

    sub._rankdef_positive384_fast = positive
    sub._e204_certify_rankdef512_output = certificate
    try:
        with patched(candidate):
            output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
        sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
    if len(positive_masks) != 1 or len(outer_masks) != 1:
        raise RuntimeError(
            f"mask capture mismatch positive={len(positive_masks)} outer={len(outer_masks)}"
        )
    return output, positive_masks[0], outer_masks[0]


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def positive(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL_POSITIVE(projected)

    sub._rankdef_positive384_fast = positive
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
    if len(captured) != 1:
        raise RuntimeError(f"positive capture mismatch: {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def stage(projected, candidate):
    with patched(candidate):
        return ORIGINAL_POSITIVE(projected)


def check(matrix, output):
    checker = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": checker, "all_finite": finite,
            "passed": bool(checker[0] and finite)}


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


def paired(old, new, pairs, label, lines):
    for function in (old, new, new, old):
        output = function(); del output
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index % 2:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        old_samples.append(row["old"])
        new_samples.append(row["new"])
        savings.append(row["old"] - row["new"])
        line = (
            f"{label} pair={index + 1:02d}/{pairs} old={row['old']:.6f} "
            f"new={row['new']:.6f} saving={savings[-1]:+.6f}"
        )
        print(line, flush=True); lines.append(line)
        watchdog(f"{label}_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


def indices(mask):
    return [int(x) for x in torch.nonzero(mask)[:, 0].cpu().tolist()]


@torch.no_grad()
def main():
    watchdog("start")
    before = environment()
    lines = [f"start_hash={source_hash()}"]
    actual, _ = matrix_for()
    production_output, projected = capture_projected(actual)
    production_check = check(actual, production_output)
    del production_output

    rows = []
    strict = production_check["passed"]
    for rotation in (None, *ROTATIONS):
        matrix, declared = (
            (actual, 770003) if rotation is None else matrix_for(rotation)
        )
        prod_output, prod_positive, prod_outer = parent_with_masks(matrix, False)
        cand_output, cand_positive, cand_outer = parent_with_masks(matrix, True)
        prod_check = check(matrix, prod_output)
        cand_check = check(matrix, cand_output)
        positive_equal = bool(torch.equal(prod_positive, cand_positive))
        outer_equal = bool(torch.equal(prod_outer, cand_outer))
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "production": prod_check,
            "candidate": cand_check,
            "production_positive_fallback_indices": indices(prod_positive),
            "candidate_positive_fallback_indices": indices(cand_positive),
            "positive_fallback_mask_equal": positive_equal,
            "production_outer_repair_indices": indices(prod_outer),
            "candidate_outer_repair_indices": indices(cand_outer),
            "outer_repair_mask_equal": outer_equal,
        }
        row["passed"] = bool(
            prod_check["passed"] and cand_check["passed"]
            and positive_equal and outer_equal
        )
        strict &= row["passed"]
        rows.append(row)
        line = (
            f"rotation={rotation} strict={cand_check['passed']} "
            f"positive={indices(prod_positive)}/{indices(cand_positive)} "
            f"outer={indices(prod_outer)}/{indices(cand_outer)} "
            f"equal={positive_equal and outer_equal}"
        )
        print(line, flush=True); lines.append(line)
        watchdog(f"screen_{rotation}")
        del prod_output, cand_output
        if rotation is not None:
            del matrix

    stage_timing = None
    parent_timing = None
    if strict:
        stage_timing = paired(
            lambda: stage(projected, False),
            lambda: stage(projected, True),
            24, "stage", lines,
        )
        parent_timing = paired(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            32, "parent", lines,
        )
    gate = bool(
        strict and parent_timing["paired_saving_median_ms"] >= 0.5
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_SCREEN" if not strict else "NO_GO_PARENT"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E706 rankdef positive384 root sign iterations 5 to 4",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "retained": [
            "all projector powers and three root CQR checkpoints after sign",
            "active complete complement",
            "child/root Rayleigh-Ritz windows and local16 repair",
            "outer full512 Newton and E204 certificate",
        ],
        "production_actual": production_check,
        "projected_shape": list(projected.shape),
        "checks": rows,
        "strict_and_both_masks_equal": strict,
        "stage24": stage_timing,
        "parent32": parent_timing,
        "gate": {"required_saving_ms": 0.5, "required_wins": 24,
                 "required_pairs": 32, "passed": gate},
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} strict={strict} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision, "strict": strict,
        "stage": stage_timing, "parent": parent_timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
