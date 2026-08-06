"""Route-local dense1024 child n512/r256 complete-QR finish."""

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


EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
GPU3_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e708_dense1024_child_complete_qr.json"
LOG = ROOT / "results/e708_dense1024_child_complete_qr.log"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_DENSE = sub._dense_1024_specialized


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


def build_candidate_finish():
    source = inspect.getsource(ORIGINAL_FINISH).replace(
        "def _asymmetric_split_finish(",
        "def _e708_asymmetric_split_finish(", 1,
    )
    old_if = "    if complete_qr:\n"
    new_if = (
        "    if complete_qr or (\n"
        "        n == 512 and rank == 256 and direct_complement\n"
        "    ):\n"
    )
    if source.count(old_if) != 1:
        raise RuntimeError("complete-QR condition anchor changed")
    source = source.replace(old_if, new_if, 1)
    old_branch = '''        elif n == 768 and rank == 384:
            basis = _nearrank_complete_qr768(low.contiguous())
        else:
'''
    new_branch = '''        elif n == 768 and rank == 384:
            basis = _nearrank_complete_qr768(low.contiguous())
        elif n == 512 and rank == 256 and direct_complement:
            basis = mixed_qr_active(
                low.contiguous(), complete=True, module=None
            )
        else:
'''
    if source.count(old_branch) != 1:
        raise RuntimeError("complete-QR shape branch anchor changed")
    source = source.replace(old_branch, new_branch, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_e708_asymmetric_split_finish"]


CANDIDATE_FINISH = build_candidate_finish()


@contextlib.contextmanager
def patched(candidate):
    sub._asymmetric_split_finish = (
        CANDIDATE_FINISH if candidate else ORIGINAL_FINISH
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def matrix_for(case, rotation=None):
    base = 75342 if case == "pure" else 770002
    declared = base if rotation is None else _combine(base, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared),
        "dense" if case == "pure" else "mixed",
    ), declared


@torch.no_grad()
def repair_mask(
    data, vectors, values, windows, *, adaptive_gap_count=0,
    eigen_margin=0.975, residual_probe_count=0,
    residual_probe_threshold=0.0, matrix_scale=None,
):
    if adaptive_gap_count or residual_probe_count:
        raise RuntimeError("unexpected dense1024 certificate mode")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        n = data.shape[-1]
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
        residual = data @ selected - selected * selected_values[:, None, :]
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        matrix_scale = matrix_scale.clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        count = selected.shape[-1]
        orthogonality_score = (
            selected.mT @ selected - torch.eye(count, device=data.device)
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / value_scale[:, 0]
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= eigen_margin * 200.0 * n * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * n * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def parent_with_mask(matrix, candidate):
    masks = []

    def certificate(data, vectors, values, windows=(), **kwargs):
        masks.append(
            repair_mask(data, vectors, values, windows, **kwargs).detach().clone()
        )
        return ORIGINAL_CERTIFICATE(data, vectors, values, windows, **kwargs)

    sub._certify_eigh_output = certificate
    try:
        with patched(candidate):
            output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"dense certificate capture count: {len(masks)}")
    return output, masks[0]


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_stage(matrix):
    captured = []
    dense_inputs = []

    def dense_capture(data, **kwargs):
        dense_inputs.append(data.detach())
        return ORIGINAL_DENSE(data, **kwargs)

    def capture(
        child_matrix, eye, low_projector, low, *,
        range_iterations, reorthogonalize_every, orthogonalize_fn,
        power_range_iteration, high_iterations, direct_complement,
        normalize_high, complete_qr=False,
    ):
        if (
            child_matrix.shape[-1] == 512
            and low.shape[-1] == 256
            and direct_complement
        ):
            captured.append((
                child_matrix.detach(), eye.detach(), low_projector.detach(),
                low.detach(), {
                    "range_iterations": range_iterations,
                    "reorthogonalize_every": reorthogonalize_every,
                    "orthogonalize_fn": orthogonalize_fn,
                    "power_range_iteration": power_range_iteration,
                    "high_iterations": high_iterations,
                    "direct_complement": direct_complement,
                    "normalize_high": normalize_high,
                    "complete_qr": complete_qr,
                },
            ))
        return ORIGINAL_FINISH(
            child_matrix, eye, low_projector, low,
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=high_iterations,
            direct_complement=direct_complement,
            normalize_high=normalize_high,
            complete_qr=complete_qr,
        )

    sub._dense_1024_specialized = dense_capture
    sub._asymmetric_split_finish = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH
        sub._dense_1024_specialized = ORIGINAL_DENSE
    if len(captured) != 1 or len(dense_inputs) != 1:
        raise RuntimeError(
            f"capture counts child={len(captured)} dense={len(dense_inputs)}"
        )
    return output, (captured[0], dense_inputs[0])


@torch.no_grad()
def stage(state, candidate):
    _, dense_input = state
    with patched(candidate):
        return ORIGINAL_DENSE(dense_input)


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
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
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
        old_samples.append(row["old"]); new_samples.append(row["new"])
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
    cases = {}
    all_strict = True
    for case in ("pure", "mixed"):
        actual, _ = matrix_for(case)
        production_output, state = capture_stage(actual)
        production_actual = checked(actual, production_output)
        del production_output
        rows = []
        strict = production_actual["passed"]
        for rotation in (None, *ROTATIONS):
            matrix, declared = (
                (actual, 75342 if case == "pure" else 770002)
                if rotation is None else matrix_for(case, rotation)
            )
            prod_output, prod_mask = parent_with_mask(matrix, False)
            cand_output, cand_mask = parent_with_mask(matrix, True)
            prod_check = checked(matrix, prod_output)
            cand_check = checked(matrix, cand_output)
            equal = bool(torch.equal(prod_mask, cand_mask))
            row = {
                "rotation": rotation, "declared_seed": declared,
                "production": prod_check, "candidate": cand_check,
                "production_repair_indices": indices(prod_mask),
                "candidate_repair_indices": indices(cand_mask),
                "repair_mask_equal": equal,
            }
            row["passed"] = bool(
                prod_check["passed"] and cand_check["passed"] and equal
            )
            strict &= row["passed"]
            rows.append(row)
            line = (
                f"case={case} rotation={rotation} strict={cand_check['passed']} "
                f"repair={indices(prod_mask)}/{indices(cand_mask)} equal={equal}"
            )
            print(line, flush=True); lines.append(line)
            watchdog(f"screen_{case}_{rotation}")
            del prod_output, cand_output
            if rotation is not None:
                del matrix
        stage_timing = None
        parent_timing = None
        if strict:
            stage_timing = paired(
                lambda state=state: stage(state, False),
                lambda state=state: stage(state, True),
                24, f"stage_{case}", lines,
            )
            parent_timing = paired(
                lambda actual=actual: parent(actual, False),
                lambda actual=actual: parent(actual, True),
                32, f"parent_{case}", lines,
            )
        cases[case] = {
            "production_actual": production_actual,
            "child_finish_shape": list(state[0][0].shape),
            "dense_stage_shape": list(state[1].shape),
            "checks": rows,
            "strict_and_repair_mask_equal": strict,
            "stage24": stage_timing,
            "parent32": parent_timing,
        }
        all_strict &= strict
        del actual, state

    gates = {
        case: bool(
            row["strict_and_repair_mask_equal"]
            and row["parent32"]["paired_saving_median_ms"] >= 0.5
            and row["parent32"]["candidate_faster_pairs"] >= 24
        )
        for case, row in cases.items()
    }
    decision = "PROMOTE" if all_strict and any(gates.values()) else (
        "NO_GO_SCREEN" if not all_strict else "NO_GO_PARENT"
    )
    watchdog("finish")
    after = environment()
    result = {
        "experiment": "E708 dense1024 child n512/r256 complete QR",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "scope": (
            "only _asymmetric_split_finish n512/r256 direct-complement calls; "
            "root n1024/r512 complete QR and all other shapes unchanged"
        ),
        "retained": [
            "all sign/range iterations and low CQR checkpoints",
            "n256 leaves and child/root boundary Rayleigh-Ritz",
            "outer n1024 Newton, Rayleigh values, and certificate",
        ],
        "cases": cases,
        "gates": gates,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={decision} gates={gates}")
    LOG.write_text("\n".join(lines) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision, "gates": gates,
        "pure": {"stage": cases['pure']['stage24'],
                 "parent": cases['pure']['parent32']},
        "mixed": {"stage": cases['mixed']['stage24'],
                  "parent": cases['mixed']['parent32']},
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
