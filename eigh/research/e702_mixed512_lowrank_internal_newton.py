"""Ablate lowrank positive384 child/root Newton steps, research only."""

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
OUTPUT = ROOT / "results/e702_mixed512_lowrank_internal_newton.json"
LOG = ROOT / "results/e702_mixed512_lowrank_internal_newton.log"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_POSITIVE = sub._e212_mixed_positive384_eigh
ORIGINAL_CERTIFICATE = sub._e668_certify_mixed512_output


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


def build_variant(skip_child, skip_root):
    label = (
        "skip_both" if skip_child and skip_root
        else "skip_child" if skip_child else "skip_root"
    )
    source = inspect.getsource(ORIGINAL_POSITIVE).replace(
        "def _e212_mixed_positive384_eigh(", f"def _e702_{label}(", 1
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
        raise RuntimeError("positive384 Newton anchor changed")
    if skip_child:
        source = source.replace(child, "", 1)
    if skip_root:
        source = source.replace(root, "", 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace[f"_e702_{label}"]


VARIANTS = {
    "skip_child": build_variant(True, False),
    "skip_root": build_variant(False, True),
    "skip_both": build_variant(True, True),
}


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@contextlib.contextmanager
def variant(label):
    sub._e212_mixed_positive384_eigh = (
        ORIGINAL_POSITIVE if label == "production" else VARIANTS[label]
    )
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE


def selected_inputs(data, vectors, values, windows):
    chunks = []
    n = data.shape[-1]
    for numerator, denominator, left, right in windows:
        center = numerator * n // denominator
        chunks.append(torch.arange(
            max(0, center + left), min(n, center + right), device=data.device
        ))
    indices = torch.cat(chunks)
    return vectors.index_select(2, indices), values.index_select(1, indices)


@torch.no_grad()
def certificate_repair_mask(data, vectors, values, windows, eigen_margin):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        selected, selected_values = selected_inputs(
            data, vectors, values, windows
        )
        residual = data @ selected - selected * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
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
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= eigen_margin * 200.0 * 512.0 * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * 512.0 * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def parent_with_mask(matrix, label):
    masks = []

    def certificate(data, vectors, values, windows, eigen_margin):
        repair = certificate_repair_mask(
            data, vectors, values, windows, eigen_margin
        )
        masks.append(repair.detach().clone())
        return ORIGINAL_CERTIFICATE(
            data, vectors, values, windows, eigen_margin
        )

    sub._e668_certify_mixed512_output = certificate
    try:
        with variant(label):
            output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e668_certify_mixed512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"expected one lowrank certificate, got {len(masks)}")
    return output, masks[0]


@torch.no_grad()
def parent(matrix, label):
    with variant(label):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_projected(matrix):
    captured = []

    def capture(projected):
        captured.append(projected.detach().clone())
        return ORIGINAL_POSITIVE(projected)

    sub._e212_mixed_positive384_eigh = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL_POSITIVE
    if len(captured) != 1:
        raise RuntimeError(f"expected one positive384 capture, got {len(captured)}")
    return output, captured[0]


@torch.no_grad()
def stage(projected, label):
    function = ORIGINAL_POSITIVE if label == "production" else VARIANTS[label]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return function(projected)
    finally:
        torch.set_float32_matmul_precision(previous)


def checked(matrix, output):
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
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (
            (("production", old), ("candidate", new))
            if index % 2 == 0
            else (("candidate", new), ("production", old))
        )
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{index + 1}")
    prod = statistics.median(samples["production"])
    cand = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": prod,
        "candidate_median_ms": cand,
        "independent_saving_ms": prod - cand,
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    watchdog("start")
    before = environment()
    lines = [f"start_hash={source_hash()}"]
    actual, _ = matrix_for()
    production_output, projected = capture_projected(actual)
    production_actual = checked(actual, production_output)
    del production_output

    stage_checks = {}
    stage_timings = {}
    for label in VARIANTS:
        output = stage(projected, label)
        stage_checks[label] = checked(projected, output)
        del output
        stage_timings[label] = paired(
            lambda: stage(projected, "production"),
            lambda label=label: stage(projected, label),
            24, f"stage_{label}", lines,
        )
    watchdog("after_stage")

    screens = {}
    passing = []
    for label in VARIANTS:
        rows = []
        # This internal positive384 factor is not the public eigensolver
        # boundary: even production relies on the retained outer full512
        # Newton before the authoritative checker/certificate.  Record its
        # standalone diagnostic above, but gate on full-parent strictness and
        # certificate repair-mask parity, matching the E681 audit semantics.
        variant_pass = True
        for rotation in (None, *ROTATIONS):
            matrix, declared = (
                (actual, 770001) if rotation is None else matrix_for(rotation)
            )
            prod_output, prod_mask = parent_with_mask(matrix, "production")
            cand_output, cand_mask = parent_with_mask(matrix, label)
            prod_check = checked(matrix, prod_output)
            cand_check = checked(matrix, cand_output)
            mask_equal = bool(torch.equal(prod_mask, cand_mask))
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "production": prod_check,
                "candidate": cand_check,
                "production_repair_rows": int(prod_mask.sum().item()),
                "candidate_repair_rows": int(cand_mask.sum().item()),
                "production_repair_indices": [
                    int(x) for x in torch.nonzero(prod_mask)[:, 0].cpu().tolist()
                ],
                "candidate_repair_indices": [
                    int(x) for x in torch.nonzero(cand_mask)[:, 0].cpu().tolist()
                ],
                "repair_mask_equal": mask_equal,
            }
            row["passed"] = bool(
                prod_check["passed"] and cand_check["passed"] and mask_equal
            )
            rows.append(row)
            variant_pass &= row["passed"]
            line = (
                f"screen={label} rotation={rotation} "
                f"strict={cand_check['passed']} prod_repair="
                f"{row['production_repair_indices']} cand_repair="
                f"{row['candidate_repair_indices']} equal={mask_equal}"
            )
            print(line, flush=True)
            lines.append(line)
            watchdog(f"screen_{label}_{rotation}")
            del prod_output, cand_output
            if rotation is not None:
                del matrix
        screens[label] = {"rows": rows, "passed": bool(variant_pass)}
        if variant_pass:
            passing.append(label)

    chosen = None
    parent_timing = None
    if passing:
        chosen = max(
            passing,
            key=lambda name: stage_timings[name]["paired_saving_median_ms"],
        )
        parent_timing = paired(
            lambda: parent(actual, "production"),
            lambda: parent(actual, chosen),
            32, f"parent_{chosen}", lines,
        )
    gate = bool(
        chosen is not None
        and parent_timing["paired_saving_median_ms"] >= 0.50
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_SCREEN" if not passing else "NO_GO_PARENT"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E702 mixed512 lowrank positive384 internal Newton removal",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "retained": [
            "child and root Rayleigh-Ritz windows",
            "Rayleigh values and local16 repair",
            "outer _e212_mixed_lowrank512 full512 Newton",
            "outer E668-backed _certify_eigh_output",
        ],
        "production_actual": production_actual,
        "projected_shape": list(projected.shape),
        "stage_checks": stage_checks,
        "stage24": stage_timings,
        "screens": screens,
        "passing_variants": passing,
        "chosen": chosen,
        "parent32": parent_timing,
        "gate": {"required_saving_ms": 0.50, "required_wins": 24,
                 "required_pairs": 32, "passed": gate},
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} chosen={chosen} gate={gate}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision,
        "chosen": chosen,
        "stage": stage_timings,
        "parent": parent_timing,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
