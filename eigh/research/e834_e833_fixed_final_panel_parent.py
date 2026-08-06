"""E834: rerun E833 after fixing the final square-panel reconstruction.

This harness deliberately loads the archived 504cd8ce submission as the
``submission`` module, so an agent's temporary edit to the workspace source
cannot contaminate the result.  It leaves submission.py and the archived
snapshot untouched.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
EXPECTED_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e834_e833_fixed_final_panel_parent.json"
LOG = ROOT / "results/e834_e833_fixed_final_panel_parent.log"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
BLOCK = 32
N = 1024
CLUSTER = 4
COMPONENT_PAIRS = 12
PARENT_PAIRS = 20


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_snapshot():
    observed = file_hash(SNAPSHOT)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"archived snapshot drift: {observed}")
    spec = importlib.util.spec_from_file_location("submission", SNAPSHOT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {SNAPSHOT}")
    module = importlib.util.module_from_spec(spec)
    # All imported research helpers must bind to the archived module too.
    sys.modules["submission"] = module
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(ROOT))
sub = load_snapshot()

import reference as ref
from eval import _combine
from reference import check_implementation, generate_input
from research import e822_cluster_resident_gram_t32 as old_base
from research import e822_standalone_cluster_gram_t32 as standalone
from research import e833_cluster_entry_sharded_gram as e833
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ORIGINAL_EXACT = sub._e549_owned_exact1024
SHARED_BYTES = e833.SHARED_BYTES


def environment(stage: str) -> dict:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != EXPECTED_UUID:
        raise RuntimeError(f"expected physical GPU1 {EXPECTED_UUID}, got {uuid}")
    if current != default:
        raise RuntimeError("default CUDA stream required")
    active_hash = file_hash(ROOT / "submission.py")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "default_stream_verified": True,
        "foreign_processes": foreign,
        "isolated_snapshot": str(SNAPSHOT.relative_to(ROOT)),
        "isolated_snapshot_sha256": file_hash(SNAPSHOT),
        "active_submission_sha256_ignored": active_hash,
    }


@torch.no_grad()
def route_masks(matrix: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(matrix)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered)


def compare(left: torch.Tensor, right: torch.Tensor) -> dict:
    difference = (left - right).abs()
    finite = torch.isfinite(left) & torch.isfinite(right)
    finite_difference = difference[finite]
    return {
        "bitwise": bool(torch.equal(left, right)),
        "max_abs": (
            float(finite_difference.max().item())
            if finite_difference.numel()
            else float("nan")
        ),
        "different_elements": int((left != right).sum().item()),
        "left_finite": bool(torch.isfinite(left).all().item()),
        "right_finite": bool(torch.isfinite(right).all().item()),
    }


def reconstruct_final_v_fixed(
    qr_output: torch.Tensor, active_start: int, panel_start: int
) -> torch.Tensor:
    factored = qr_output[
        :, active_start:, panel_start : panel_start + BLOCK
    ]
    identity = torch.eye(
        BLOCK, device=qr_output.device, dtype=qr_output.dtype
    ).expand(qr_output.shape[0], -1, -1)
    return (torch.tril(factored, diagonal=-1) + identity).mT.contiguous().mT


def reconstruct_final_v_buggy(
    qr_output: torch.Tensor, active_start: int
) -> torch.Tensor:
    # Exact copy of the old research helper.  At active_start=992 this reads
    # cols 992:1024 although QR wrote the panel to cols 960:992.
    factored = qr_output[:, active_start:, N - BLOCK : N]
    identity = torch.eye(
        BLOCK, device=qr_output.device, dtype=qr_output.dtype
    ).expand(qr_output.shape[0], -1, -1)
    return (torch.tril(factored, diagonal=-1) + identity).mT.contiguous().mT


def allocate_outputs(panels):
    return [torch.empty_like(item[2]) for item in panels]


@torch.no_grad()
def fixed_capture(matrix: torch.Tensor):
    """Production dense-to-band sequence with corrected final V extraction."""
    batch = matrix.shape[0]
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, N), device=matrix.device, dtype=torch.float32)
    panels = []
    for panel_id, panel_start in enumerate(range(0, N - BLOCK, BLOCK)):
        active_start = panel_start + BLOCK
        rows = N - active_start
        v32 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float16
        ).transpose(1, 2)
        sub._panel_kernels(N)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=old_base.panel_shared_bytes(rows, False),
            args=(
                reduced[:, active_start:, panel_start : panel_start + BLOCK],
                qr_output[:, active_start:, panel_start : panel_start + BLOCK],
                tau[:, panel_start : panel_start + BLOCK],
                v32,
                v16,
            ),
        )
        if rows == BLOCK:
            v32 = reconstruct_final_v_fixed(
                qr_output, active_start, panel_start
            )
        triangular = torch.empty(
            (batch, BLOCK, BLOCK), device=matrix.device, dtype=torch.float32
        )
        sub._e197_fused_gram_t32_kernel().launch(
            grid=(batch, 1, 1),
            block=(512, 1, 1),
            shared_mem=(2 * BLOCK * BLOCK + 16 * 16) * 4,
            args=(
                v32,
                tau[:, panel_start : panel_start + BLOCK],
                triangular,
                rows,
                N,
            ),
        )
        reduced = sub._e549_symmetric_compact_block_update(
            reduced,
            v32,
            triangular,
            active_start=active_start,
            precision="tf32",
        )
        panels.append((active_start, v32, triangular))
    torch.cuda.synchronize()
    return reduced, panels, tau, qr_output


@torch.no_grad()
def launch_entry_sharded(kernel, panels, tau, outputs):
    for panel_id, (active_start, v32, _) in enumerate(panels):
        rows = N - active_start
        kernel.launch(
            grid=(v32.shape[0] * CLUSTER, 1, 1),
            block=(512, 1, 1),
            shared_mem=SHARED_BYTES,
            args=(
                v32,
                tau[:, panel_id * BLOCK : (panel_id + 1) * BLOCK],
                outputs[panel_id],
                rows,
                N,
            ),
        )
    return outputs


@torch.no_grad()
def launch_baseline(panels, tau, outputs):
    for panel_id, (active_start, v32, _) in enumerate(panels):
        rows = N - active_start
        sub._e197_fused_gram_t32_kernel().launch(
            grid=(v32.shape[0], 1, 1),
            block=(512, 1, 1),
            shared_mem=(2 * BLOCK * BLOCK + 16 * 16) * 4,
            args=(
                v32,
                tau[:, panel_id * BLOCK : (panel_id + 1) * BLOCK],
                outputs[panel_id],
                rows,
                N,
            ),
        )
    return outputs


@torch.no_grad()
def candidate_dense_to_band32(matrix: torch.Tensor, kernel):
    batch = matrix.shape[0]
    reduced = matrix.clone()
    qr_output = torch.empty_like(matrix)
    tau = torch.empty((batch, N), device=matrix.device, dtype=torch.float32)
    panels = []
    for panel_id, panel_start in enumerate(range(0, N - BLOCK, BLOCK)):
        active_start = panel_start + BLOCK
        rows = N - active_start
        v32 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float32
        ).transpose(1, 2)
        v16 = torch.empty(
            (batch, BLOCK, rows), device=matrix.device, dtype=torch.float16
        ).transpose(1, 2)
        sub._panel_kernels(N)[panel_id].launch(
            grid=(batch * 2, 1, 1),
            block=(128, 1, 1),
            shared_mem=old_base.panel_shared_bytes(rows, False),
            args=(
                reduced[:, active_start:, panel_start : panel_start + BLOCK],
                qr_output[:, active_start:, panel_start : panel_start + BLOCK],
                tau[:, panel_start : panel_start + BLOCK],
                v32,
                v16,
            ),
        )
        if rows == BLOCK:
            v32 = reconstruct_final_v_fixed(
                qr_output, active_start, panel_start
            )
        triangular = torch.empty(
            (batch, BLOCK, BLOCK), device=matrix.device, dtype=torch.float32
        )
        kernel.launch(
            grid=(batch * CLUSTER, 1, 1),
            block=(512, 1, 1),
            shared_mem=SHARED_BYTES,
            args=(
                v32,
                tau[:, panel_start : panel_start + BLOCK],
                triangular,
                rows,
                N,
            ),
        )
        reduced = sub._e549_symmetric_compact_block_update(
            reduced,
            v32,
            triangular,
            active_start=active_start,
            precision="tf32",
        )
        panels.append((active_start, v32, triangular))
    return reduced, panels


@torch.no_grad()
def candidate_exact(matrix: torch.Tensor, kernel):
    native_band = sub._e549_native_band32_mask(matrix)
    dense_mask = ~native_band
    dense_input = matrix[dense_mask].contiguous()
    band_input = matrix[native_band].contiguous()
    if dense_input.shape[0]:
        reduced, panels = candidate_dense_to_band32(dense_input, kernel)
    else:
        reduced, panels = dense_input, []
    band = torch.cat((reduced, band_input), dim=0)
    dense_count = dense_input.shape[0]
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    dense_vectors = (
        sub.dense_panel_backtransform(
            vectors[:dense_count].contiguous(), panels, precision="highest"
        )
        if dense_count
        else vectors[:0]
    )
    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(matrix.shape[:-1], device=matrix.device)
    output_vectors[dense_mask] = dense_vectors
    output_values[dense_mask] = values[:dense_count]
    output_vectors[native_band] = vectors[dense_count:]
    output_values[native_band] = values[dense_count:]
    return output_vectors, output_values


@contextlib.contextmanager
def patched_exact(kernel, candidate: bool):
    sub._e549_owned_exact1024 = (
        (lambda matrix: candidate_exact(matrix, kernel))
        if candidate
        else ORIGINAL_EXACT
    )
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_EXACT


@torch.no_grad()
def parent_call(data: torch.Tensor, kernel, candidate: bool):
    with patched_exact(kernel, candidate):
        return sub.custom_kernel(data)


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


def paired(old_fn, new_fn, pairs: int) -> dict:
    old_fn()
    new_fn()
    new_fn()
    old_fn()
    torch.cuda.synchronize()
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, old_fn), (True, new_fn))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        old.append(row[False])
        new.append(row[True])
        savings.append(row[False] - row[True])
        print(
            f"pair={index + 1:02d}/{pairs} old={old[-1]:.6f} "
            f"new={new[-1]:.6f} saving={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "independent_saving_ms": statistics.median(old) - statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(item > 0 for item in savings),
        "old_samples_ms": old,
        "new_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    environment_start = environment("start")
    kernel = e833.compile_kernel()
    effective_seed = benchmark_input_seed(DECLARED_SEED)
    data = generate_input(60, N, 2, effective_seed, "mixed")
    labels = mixed_labels(60, N, effective_seed)
    _, _, _, exact_mask = route_masks(data)
    exact = data[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    band_id = list(ref._MIXED_PROFILES).index("band")
    dense = exact[exact_labels != band_id].contiguous()
    band_count = int((exact_labels == band_id).sum().item())
    if exact.shape[0] != 31 or dense.shape[0] != 20:
        raise RuntimeError(
            f"expected exact31/dense20, got {exact.shape[0]}/{dense.shape[0]}"
        )

    fixed_band, fixed_panels, tau, qr_output = fixed_capture(dense)
    production_band, production_panels = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    capture_panels = []
    capture_all_bitwise = compare(fixed_band, production_band)["bitwise"]
    for panel_id, (fixed_panel, production_panel) in enumerate(
        zip(fixed_panels, production_panels)
    ):
        v_delta = compare(fixed_panel[1], production_panel[1])
        t_delta = compare(fixed_panel[2], production_panel[2])
        capture_all_bitwise &= v_delta["bitwise"] and t_delta["bitwise"]
        capture_panels.append(
            {
                "panel_id": panel_id,
                "rows": N - fixed_panel[0],
                "v32": v_delta,
                "triangular": t_delta,
            }
        )

    final_panel_start = N - 2 * BLOCK
    final_active_start = N - BLOCK
    buggy_final_v = reconstruct_final_v_buggy(qr_output, final_active_start)
    fixed_final_v = reconstruct_final_v_fixed(
        qr_output, final_active_start, final_panel_start
    )
    final_panel_audit = {
        "active_start": final_active_start,
        "qr_write_columns": [final_panel_start, final_panel_start + BLOCK],
        "old_buggy_read_columns": [N - BLOCK, N],
        "fixed_read_columns": [final_panel_start, final_panel_start + BLOCK],
        "buggy_vs_production": compare(
            buggy_final_v, production_panels[-1][1]
        ),
        "fixed_vs_production": compare(
            fixed_final_v, production_panels[-1][1]
        ),
    }

    baseline_outputs = allocate_outputs(fixed_panels)
    candidate_outputs = allocate_outputs(fixed_panels)
    old_component = lambda: launch_baseline(
        fixed_panels, tau, baseline_outputs
    )
    new_component = lambda: launch_entry_sharded(
        kernel, fixed_panels, tau, candidate_outputs
    )
    old_component()
    new_component()
    torch.cuda.synchronize()
    stage_deltas = []
    stage_all_bitwise = True
    for panel_id in range(len(fixed_panels)):
        delta = compare(candidate_outputs[panel_id], baseline_outputs[panel_id])
        stage_all_bitwise &= delta["bitwise"]
        stage_deltas.append(
            {
                "panel_id": panel_id,
                "rows": N - fixed_panels[panel_id][0],
                **delta,
            }
        )
    component_timing = paired(
        old_component, new_component, COMPONENT_PAIRS
    )

    production_exact = ORIGINAL_EXACT(exact)
    candidate_exact_output = candidate_exact(exact, kernel)
    production_parent = parent_call(data, kernel, False)
    candidate_parent = parent_call(data, kernel, True)
    correctness = {
        "production_exact31": list(
            check_implementation(exact, production_exact)
        ),
        "candidate_exact31": list(
            check_implementation(exact, candidate_exact_output)
        ),
        "production_parent60": list(
            check_implementation(data, production_parent)
        ),
        "candidate_parent60": list(
            check_implementation(data, candidate_parent)
        ),
        "exact_output_vectors": compare(
            production_exact[0], candidate_exact_output[0]
        ),
        "exact_output_values": compare(
            production_exact[1], candidate_exact_output[1]
        ),
    }
    del production_exact, candidate_exact_output
    del production_parent, candidate_parent

    rotations = []
    for rotation in ROTATIONS:
        declared = _combine(DECLARED_SEED, rotation)
        rotated = generate_input(
            60, N, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent_call(rotated, kernel, True)
        checker = list(check_implementation(rotated, output))
        rotations.append({"rotation": rotation, "checker": checker})
        print(f"rotation={rotation} checker={checker}", flush=True)
        del output, rotated

    old_parent = lambda: parent_call(data, kernel, False)
    new_parent = lambda: parent_call(data, kernel, True)
    parent_timing = paired(old_parent, new_parent, PARENT_PAIRS)

    passed = (
        capture_all_bitwise
        and stage_all_bitwise
        and correctness["candidate_exact31"][0]
        and correctness["candidate_parent60"][0]
        and len(rotations) == len(ROTATIONS)
        and all(item["checker"][0] for item in rotations)
    )
    result = {
        "experiment": "E834 E833 entry-sharded Gram with fixed final panel",
        "environment_start": environment_start,
        "isolation": {
            "snapshot_sha256": file_hash(SNAPSHOT),
            "active_submission_imported": False,
            "production_dense_to_band_precision": "tf32",
            "submission_modified": False,
        },
        "input": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": effective_seed,
            "exact_count": int(exact.shape[0]),
            "dense_count": int(dense.shape[0]),
            "native_band_count": band_count,
            "panels": len(fixed_panels),
        },
        "final_panel_audit": final_panel_audit,
        "fixed_capture_vs_production": {
            "all_panels_and_band_bitwise": capture_all_bitwise,
            "final_band": compare(fixed_band, production_band),
            "panels": capture_panels,
        },
        "entry_sharded_vs_baseline": {
            "all_panels_bitwise": stage_all_bitwise,
            "panels": stage_deltas,
            "paired_component_timing": component_timing,
        },
        "correctness": correctness,
        "rotations": rotations,
        "parent_paired": parent_timing,
        "decision": (
            "GO_CORRECTNESS_PARENT_POSITIVE"
            if passed and parent_timing["paired_saving_median_ms"] > 0
            else "NO_GO_CORRECTNESS_OR_PARENT"
        ),
        "environment_finish": environment("finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    LOG.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
