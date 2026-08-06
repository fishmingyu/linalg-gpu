"""E821: replace scalar strict-lower Gram with SM100 Gram + existing T32."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e821_mixed1024_tensor_gram_504cd8ce.json"
LOG = ROOT / "results/e821_mixed1024_tensor_gram_504cd8ce.log"


def load_submission():
    spec = importlib.util.spec_from_file_location("e821_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch uuid={uuid} stream={current}/{default}")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


@triton.jit
def _gram32_tf32x3_kernel(panel, gram, panel_rows, BLOCK_K: tl.constexpr):
    batch = tl.program_id(0)
    rows = tl.arange(0, BLOCK_K)
    columns = tl.arange(0, 32)
    values = tl.load(
        panel + batch * panel_rows * 32
        + rows[:, None] + columns[None, :] * panel_rows,
        mask=rows[:, None] < panel_rows,
        other=0.0,
    )
    product = tl.dot(tl.trans(values), values, input_precision="tf32x3")
    tl.store(
        gram + batch * 32 * 32 + columns[:, None] * 32 + columns[None, :],
        product,
    )


class AlternativeGramT32:
    def __init__(self, variant: str):
        self.variant = variant

    def launch(self, grid, block, args, shared_mem=0):
        panel, tau, output, panel_rows, tau_stride = args
        batch = panel.shape[0]
        gram = torch.empty((batch, 32, 32), device=panel.device)
        if self.variant in ("bmm_highest", "bmm_high"):
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision(
                "highest" if self.variant == "bmm_highest" else "high"
            )
            gram = torch.bmm(panel.transpose(1, 2), panel)
            torch.set_float32_matmul_precision(previous)
        elif self.variant == "triton_tf32x3":
            _gram32_tf32x3_kernel[(batch,)](
                panel,
                gram,
                panel_rows,
                BLOCK_K=triton.next_power_of_2(panel_rows),
                num_warps=8,
                num_stages=2,
            )
        else:
            raise ValueError(self.variant)
        sub._t32_kernel().launch(
            grid=(batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=(32 * 32 * 2 + 16 * 16) * 4,
            args=(gram, tau, output, tau_stride),
        )


ORIGINAL_BUILDER = sub._e197_fused_gram_t32_kernel
ALTERNATIVES = {
    name: AlternativeGramT32(name)
    for name in ("bmm_highest", "bmm_high", "triton_tf32x3")
}


@contextmanager
def patched(variant: str):
    if variant != "production_scalar":
        launcher = ALTERNATIVES[variant]
        sub._e197_fused_gram_t32_kernel = lambda: launcher
    try:
        yield
    finally:
        sub._e197_fused_gram_t32_kernel = ORIGINAL_BUILDER


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def route_inputs(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    exact_input = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_input)
    dense_exact = exact_input[~native].contiguous()
    torch.cuda.synchronize()
    return {
        "repeated_profile": repeated,
        "stats": stats,
        "exact_input": exact_input,
        "dense_exact": dense_exact,
        "counts": {
            "dense_specialist": int(dense.sum().item()),
            "repeated": int(repeated.sum().item()),
            "clustered": int(clustered.sum().item()),
            "exact": int(exact.sum().item()),
            "exact_dense": int((~native).sum().item()),
            "exact_native_band": int(native.sum().item()),
        },
    }


def dense_stage(dense, variant):
    with patched(variant):
        return sub.dense_to_band32(
            dense, precision="tf32", save_panels=True, symmetric_update=True
        )


def exact_stage(exact_input, variant):
    with patched(variant):
        return sub._e549_owned_exact1024(exact_input)


def full_parent(data, variant):
    with patched(variant):
        return sub.custom_kernel(data)


def measure(function, repeats=10):
    for _ in range(2):
        output = function(); del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def arithmetic_delta(reference, candidate):
    reference_reduced, reference_panels = reference
    candidate_reduced, candidate_panels = candidate
    panel_deltas = []
    for (_, _, ref_t), (_, _, cand_t) in zip(reference_panels, candidate_panels):
        difference = (cand_t - ref_t).abs()
        panel_deltas.append(
            {
                "max_abs": float(difference.max().item()),
                "mean_abs": float(difference.mean().item()),
            }
        )
    reduced_difference = (candidate_reduced - reference_reduced).abs()
    return {
        "arithmetic_association": (
            "production accumulates each strict-lower Gram entry as scalar FP32 "
            "FMA in k order; candidate forms a full Gram with the selected "
            "SM100/PyTorch matmul association, then reuses the unchanged T32 builder"
        ),
        "reduced_max_abs": float(reduced_difference.max().item()),
        "reduced_mean_abs": float(reduced_difference.mean().item()),
        "triangular_max_abs": max(row["max_abs"] for row in panel_deltas),
        "triangular_mean_abs_max_panel": max(row["mean_abs"] for row in panel_deltas),
        "panels": panel_deltas,
    }


def run_with_fallback_trace(data, variant):
    original_eigh = torch.linalg.eigh
    fallback_shapes = []

    def traced(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 1024:
            fallback_shapes.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = full_parent(data, variant)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, fallback_shapes


def paired_parent(data, candidate, pairs=8):
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    full_parent(data, "production_scalar")
    full_parent(data, candidate)
    torch.cuda.synchronize()
    for iteration in range(pairs):
        order = ("production_scalar", candidate)
        if iteration % 2:
            order = tuple(reversed(order))
        local = {}
        for variant in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); output = full_parent(data, variant)
            end.record(); end.synchronize()
            value = float(begin.elapsed_time(end)); del output
            label = "production" if variant == "production_scalar" else "candidate"
            samples[f"{label}_ms"].append(value)
            local[label] = value
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": statistics.median(savings),
        "paired_savings_ms": savings,
        "candidate_wins": sum(value > 0 for value in savings),
    }


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    data = matrix_for()
    routed = route_inputs(data)
    exact_input = routed["exact_input"]
    dense_exact = routed["dense_exact"]
    if routed["counts"]["exact"] != 31 or routed["counts"]["exact_dense"] != 20:
        raise RuntimeError(f"unexpected route counts {routed['counts']}")

    variants = ("production_scalar", "bmm_highest", "bmm_high", "triton_tf32x3")
    stage_outputs = {}
    stage = {}
    for variant in variants:
        stage_outputs[variant] = dense_stage(dense_exact, variant)
        stage[variant] = {"timing": measure(lambda v=variant: dense_stage(dense_exact, v), 8)}
    baseline_ms = stage["production_scalar"]["timing"]["median_ms"]
    for variant in variants[1:]:
        stage[variant]["saving_ms"] = baseline_ms - stage[variant]["timing"]["median_ms"]
        stage[variant]["delta"] = arithmetic_delta(
            stage_outputs["production_scalar"], stage_outputs[variant]
        )

    exact = {}
    qualifying = []
    for variant in variants[1:]:
        if stage[variant]["saving_ms"] < 1.5:
            exact[variant] = {"skipped": "stage saving below 1.5 ms gate"}
            continue
        output = exact_stage(exact_input, variant)
        checker = check_implementation(exact_input, output)
        exact[variant] = {"checker": list(checker)}
        if checker[0]:
            qualifying.append(variant)
        del output

    # Prefer the fastest stage among candidates that pass the complete exact31 path.
    qualifying.sort(key=lambda name: stage[name]["timing"]["median_ms"])
    selected = qualifying[0] if qualifying else None
    parent = None
    rotation5907 = None
    if selected is not None:
        production_output, production_fallback = run_with_fallback_trace(
            data, "production_scalar"
        )
        candidate_output, candidate_fallback = run_with_fallback_trace(data, selected)
        production_check = check_implementation(data, production_output)
        candidate_check = check_implementation(data, candidate_output)
        fallback_equal = production_fallback == candidate_fallback
        parent = {
            "production_checker": list(production_check),
            "candidate_checker": list(candidate_check),
            "production_n1024_fallback_shapes": production_fallback,
            "candidate_n1024_fallback_shapes": candidate_fallback,
            "fallback_signature_equal": fallback_equal,
            "repair_mask": (
                "not applicable: E549 exact31 has no output repair mask; n1024 "
                "system-fallback call signatures are recorded instead"
            ),
        }
        if candidate_check[0] and fallback_equal:
            parent["paired"] = paired_parent(data, selected, 8)
            rotated = matrix_for(5907)
            rotated_output, rotated_fallback = run_with_fallback_trace(rotated, selected)
            rotation5907 = {
                "checker": list(check_implementation(rotated, rotated_output)),
                "n1024_fallback_shapes": rotated_fallback,
            }
            del rotated, rotated_output

    go = bool(
        selected is not None
        and parent is not None
        and parent["candidate_checker"][0]
        and parent["fallback_signature_equal"]
        and parent.get("paired", {}).get("median_paired_saving_ms", 0.0) > 0.0
        and rotation5907 is not None
        and rotation5907["checker"][0]
    )
    result = {
        "experiment": "E821 mixed1024 tensor-core Gram plus existing T32 builder",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "route_counts": routed["counts"],
        "stage_gate_ms": 1.5,
        "stage": stage,
        "exact31": exact,
        "selected": selected,
        "parent": parent,
        "rotation5907": rotation5907,
        "decision": "GO" if go else "NO_GO",
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"route_counts={routed['counts']}", f"baseline_stage={baseline_ms:.6f}ms"]
    for variant in variants[1:]:
        lines.append(
            f"{variant} stage={stage[variant]['timing']['median_ms']:.6f} "
            f"saving={stage[variant]['saving_ms']:.6f} exact={exact[variant]}"
        )
    lines.append(f"selected={selected} parent={parent} rotation5907={rotation5907}")
    lines.append(f"decision={result['decision']}")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
