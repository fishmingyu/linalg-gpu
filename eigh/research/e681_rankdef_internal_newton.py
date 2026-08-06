"""Research-only removal screen for rankdef512's two internal Newton steps."""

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


EXPECTED_HASH = "302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e681_rankdef_internal_newton.json"
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(result, stage):
    observed = source_hash()
    result.setdefault("hash_watchdog", []).append(
        {"stage": stage, "sha256": observed, "matches": observed == EXPECTED_HASH}
    )
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment_audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("expected CUDA_VISIBLE_DEVICES=2")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("non-default stream")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True
    )
    foreign = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if (len(fields) >= 3
                and fields[1].removeprefix("GPU-") == str(props.uuid)
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def build_variant(skip_child: bool, skip_root: bool):
    label = (
        "skip_both" if skip_child and skip_root
        else "skip_child" if skip_child
        else "skip_root"
    )
    source = inspect.getsource(ORIGINAL_POSITIVE).replace(
        "def _rankdef_positive384_fast(",
        f"def _e681_{label}(",
        1,
    )
    child = '''    child_gram = child_vectors.mT @ child_vectors
    child_gram.mul_(-0.5)
    child_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    child_vectors = child_vectors @ child_gram
'''
    root = '''    root_gram = vectors.mT @ vectors
    root_gram.mul_(-0.5)
    root_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ root_gram
'''
    if source.count(child) != 1 or source.count(root) != 1:
        raise RuntimeError("internal Newton source anchor changed")
    if skip_child:
        source = source.replace(child, "", 1)
    if skip_root:
        source = source.replace(root, "", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"_e681_{label}"]


VARIANTS = {
    "skip_child": build_variant(True, False),
    "skip_root": build_variant(False, True),
    "skip_both": build_variant(True, True),
}


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    ), declared


def certificate_mask(data, vectors, values, matrix_scale=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        windows = ((1, 4, -5, 6), (7, 16, -5, 6),
                   (5, 8, -5, 6), (13, 16, -5, 6))
        chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * n // denominator
            chunks.append(torch.arange(
                max(0, center + left), min(n, center + right), device=data.device
            ))
        indices = torch.cat(chunks)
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
            selected.mT @ selected - torch.eye(selected_count, device=data.device)
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
        probe_score = (
            compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
            / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
        )
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 200.0 * float(n) * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * float(n) * eps)
            & (probe_score <= 5.0e-3)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
            & torch.isfinite(probe_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def positive_variant(label):
    sub._rankdef_positive384_fast = (
        ORIGINAL_POSITIVE if label == "production" else VARIANTS[label]
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE


@torch.no_grad()
def parent_with_mask(matrix, label):
    masks = []

    def certificate(data, vectors, values, matrix_scale=None):
        mask = certificate_mask(data, vectors, values, matrix_scale)
        masks.append(mask.detach().clone())
        return ORIGINAL_CERTIFICATE(data, vectors, values, matrix_scale)

    with positive_variant(label):
        sub._e204_certify_rankdef512_output = certificate
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"expected one rankdef certificate, got {len(masks)}")
    return output, masks[0]


@torch.no_grad()
def parent(matrix, label):
    with positive_variant(label):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL_POSITIVE(projected)

    sub._rankdef_positive384_fast = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
    if len(captured) != 1:
        raise RuntimeError(f"expected one positive384 call, got {len(captured)}")
    return output, captured[0]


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


def paired(production, candidate, pairs, label, result):
    for function in (production, candidate, candidate, production):
        output = function(); del output
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        arms = (("old", production), ("new", candidate))
        if index % 2:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        old.append(row["old"]); new.append(row["new"])
        savings.append(row["old"] - row["new"])
        watchdog(result, f"{label}_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


def check(matrix, output):
    checked = check_implementation(matrix, output)
    finite = bool(torch.isfinite(output[0]).all().item()
                  and torch.isfinite(output[1]).all().item())
    return {"checker": [bool(checked[0]), checked[1]], "all_finite": finite}


@torch.no_grad()
def main():
    result = {
        "experiment": "E681 rankdef positive384 internal Newton removal",
        "expected_submission_sha256": EXPECTED_HASH,
        "variants": list(VARIANTS),
        "outer_newton_retained": True,
        "boundary_rayleigh_ritz_retained": True,
        "final_certificate_retained": True,
        "submission_modified": False,
    }
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit()
        actual, _ = matrix_for()
        production_output, projected = capture_projected(actual)

        result["stage24"] = {}
        for label, function in VARIANTS.items():
            result["stage24"][label] = paired(
                lambda: ORIGINAL_POSITIVE(projected),
                lambda function=function: function(projected),
                STAGE_PAIRS, f"stage_{label}", result,
            )
        watchdog(result, "mid_after_stage")

        result["screens"] = {}
        passing = []
        for label in VARIANTS:
            rows = []
            masks_equal = True
            strict = True
            for rotation in (None, *ROTATIONS):
                matrix, declared = matrix_for(rotation)
                prod_output, prod_mask = parent_with_mask(matrix, "production")
                cand_output, cand_mask = parent_with_mask(matrix, label)
                mask_equal = bool(torch.equal(prod_mask, cand_mask))
                candidate_check = check(matrix, cand_output)
                row = {
                    "rotation": rotation,
                    "declared_seed": declared,
                    "production_fallback_rows": int(prod_mask.sum().item()),
                    "candidate_fallback_rows": int(cand_mask.sum().item()),
                    "fallback_mask_equal": mask_equal,
                    "candidate": candidate_check,
                }
                rows.append(row)
                masks_equal &= mask_equal
                strict &= candidate_check["checker"][0] and candidate_check["all_finite"]
                del matrix, prod_output, cand_output
                watchdog(result, f"screen_{label}_{rotation}")
            result["screens"][label] = {
                "rows": rows,
                "all_strict": bool(strict),
                "all_fallback_masks_equal": bool(masks_equal),
            }
            if strict and masks_equal:
                passing.append(label)

        if not passing:
            result["decision"] = "NO_GO_SCREEN"
        else:
            chosen = max(
                passing,
                key=lambda label: result["stage24"][label]["paired_saving_median_ms"],
            )
            result["chosen"] = chosen
            result["parent32"] = paired(
                lambda: parent(actual, "production"),
                lambda: parent(actual, chosen),
                PARENT_PAIRS, f"parent_{chosen}", result,
            )
            parent_stats = result["parent32"]
            result["gate"] = {
                "strict_and_mask_equivalent": True,
                "parent_paired_saving_at_least_0_5ms": (
                    parent_stats["paired_saving_median_ms"] >= 0.5
                ),
                "parent_wins_at_least_24": (
                    parent_stats["candidate_faster_pairs"] >= 24
                ),
            }
            result["decision"] = (
                "PROMOTE" if all(result["gate"].values()) else "NO_GO"
            )
        watchdog(result, "post")
        result["environment_after"] = environment_audit()
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
        sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
        result["submission_sha256_at_write"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({
            "decision": result["decision"],
            "stage": {
                key: {"saving": value["paired_saving_median_ms"],
                      "wins": value["candidate_faster_pairs"]}
                for key, value in result.get("stage24", {}).items()
            },
            "chosen": result.get("chosen"),
            "parent32": result.get("parent32"),
            "gate": result.get("gate"),
            "hash": result["submission_sha256_at_write"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
