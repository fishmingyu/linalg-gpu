"""E838 source-locked nearrank profile and direct-n192 level collapse."""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import importlib.util

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / "archive/e836_candidate_0fa22f38/freeze.tar.gz"
EXPECTED_HASH = "0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98"
GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e838_nearrank_direct192_0fa22f38.json"
LOG = ROOT / "results/e838_nearrank_direct192_0fa22f38.log"


def freeze_source():
    with tarfile.open(FREEZE) as archive:
        return archive.extractfile("submission.py").read()


SOURCE_BYTES = freeze_source()
TEMP_SOURCE = Path("/tmp/e838_0fa22f38/submission.py")
TEMP_SOURCE.parent.mkdir(parents=True, exist_ok=True)
if not TEMP_SOURCE.exists() or TEMP_SOURCE.read_bytes() != SOURCE_BYTES:
    TEMP_SOURCE.write_bytes(SOURCE_BYTES)
spec = importlib.util.spec_from_file_location("e838_submission", TEMP_SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import extracted E836 freeze")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from reference import check_implementation, generate_input
from eval import _combine
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment(stage):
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
        raise RuntimeError(f"foreign physical GPU0 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign,
        "freeze_hash": digest_bytes(SOURCE_BYTES),
        "active_hash": digest(ROOT / "submission.py"),
    }


REDUCE_NAME = "e838_reduce192_block4"
N = 192
TRI = N * (N + 1) // 2
REDUCE_SHARED = (TRI + 2 * 4 * N + N + 32 + 2 * 4) * 4
SOLVE_SHARED = (TRI + 5 * N + 16) * 4


def reduce192_kernel():
    if not hasattr(reduce192_kernel, "value"):
        source = (
            sub._E185_N176_BLOCK4_REDUCE_SOURCE
            .replace(
                "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
                "constexpr int N=192,TRI=N*(N+1)/2,B=4;",
            )
            .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        )
        reduce192_kernel.value = sub.CUDAKernel(
            sub._fast_nvrtc_compile(source, REDUCE_NAME), REDUCE_NAME
        )
    return reduce192_kernel.value


@functools.cache
def solve192_kernel(steps=23):
    solve_name = f"e838_solve192_step{steps}_parallel_mgs"
    if steps not in (23, 24, 25):
        raise ValueError(f"unsupported Sturm step count: {steps}")
    if True:
        source = (
            sub._e107_solve160_source()
            .replace("constexpr int N = 160;", "constexpr int N = 192;")
            .replace("constexpr int HALF = 80;", "constexpr int HALF = 96;")
            .replace("constexpr int SORT_N = 256;", "constexpr int SORT_N = 256;")
            .replace(sub._E107_SOLVE160_NAME, solve_name)
            .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
        )
        if source.count("step < 24") != 1:
            raise RuntimeError("n192 solve step anchor changed")
        source = source.replace("step < 24", f"step < {steps}", 1)
        source = sub._parallelize_n176_adjacent_mgs(source)
        return sub.CUDAKernel(
            sub._fast_nvrtc_compile(source, solve_name), solve_name
        )


@torch.no_grad()
def direct192(matrix, steps=23):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty(matrix.shape[:-1], device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    reduce192_kernel().launch(
        (batch, 1, 1), (768, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=REDUCE_SHARED,
    )
    solve192_kernel(steps).launch(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=SOLVE_SHARED,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def root_split(matrix, split_fn, low_precision_sign):
    return split_fn(
        matrix, range_iterations=10, sign_iterations=6,
        reorthogonalize_every=5, lanczos_steps=3, lanczos_probes=2,
        range_cholesky_passes=1, fused_sign_update=True,
        final_cholesky_passes=1, skip_final_high_checkpoint=True,
        center_mode="trace_fraction", center_trace_fraction=0.8086,
        block_inverse_precision="highest", low_precision_sign=low_precision_sign,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
        asymmetric_high_iterations=0, asymmetric_complete_qr=True,
        asymmetric_skip_final_low_cqr=True,
    )


def child_split(children, split_fn, low_precision_sign):
    return split_fn(
        children, range_iterations=20, sign_iterations=9,
        reorthogonalize_every=4, lanczos_steps=3, lanczos_probes=2,
        range_cholesky_passes=1, fused_sign_update=True,
        final_cholesky_passes=1, skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.9465730329220167,
        block_inverse_precision="highest", power_range_iteration=True,
        low_precision_sign=low_precision_sign,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
    )


@torch.no_grad()
def candidate_positive(
    matrix, *, split_fn=None, low_precision_sign=False, direct_steps=23
):
    if split_fn is None:
        split_fn = sub.spectral_split_fast_cholesky
    batch = matrix.shape[0]
    basis, children = root_split(matrix, split_fn, low_precision_sign)
    child_batch = children.shape[0]
    child_basis, grandchildren = child_split(
        children, split_fn, low_precision_sign
    )
    grand_vectors, grand_values = direct192(grandchildren, direct_steps)
    child_vectors = torch.cat(
        (
            child_basis[:, :, :192] @ grand_vectors[:child_batch],
            child_basis[:, :, 192:] @ grand_vectors[child_batch:],
        ), dim=-1,
    )
    child_values = torch.cat(
        (grand_values[:child_batch], grand_values[child_batch:]), dim=-1
    )
    vectors = torch.cat(
        (
            basis[:, :, :384] @ child_vectors[:batch],
            basis[:, :, 384:] @ child_vectors[batch:],
        ), dim=-1,
    )
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    window = vectors[:, :, 376:392]
    local_values, rotation = torch.linalg.eigh(window.mT @ matrix @ window)
    vectors = vectors.clone(); values = values.clone()
    vectors[:, :, 376:392] = window @ rotation
    values[:, 376:392] = local_values
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 768, -1))
    return vectors, values


ORIGINAL_POSITIVE = sub.nearrank_positive768_candidate


@contextmanager
def patched(candidate, direct_steps=23):
    if candidate:
        replacement = functools.partial(
            candidate_positive, direct_steps=direct_steps
        )
    else:
        replacement = ORIGINAL_POSITIVE
    sub.nearrank_positive768_candidate = replacement
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = ORIGINAL_POSITIVE


def measure(function, repeats=7):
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


PROFILE_NAMES = (
    "_nearrank1024_eigh", "nearrank1024_qr_candidate",
    "nearrank_positive768_candidate", "spectral_split_fast_cholesky",
    "_rankdef_cqr192", "_rankdef_cqr96", "_e204_rankdef_n96_eigh",
    "_nearrank_complete_qr768", "_certify_eigh_output",
)


def nested_profile(data):
    originals, records = {}, []
    depth = {"value": 0}; sequence = {"value": 0}
    for name in PROFILE_NAMES:
        original = getattr(sub, name); originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
            dep, seq = depth["value"], sequence["value"]
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            sequence["value"] += 1; depth["value"] += 1
            begin.record(); output = __original(*args, **kwargs); end.record()
            depth["value"] -= 1; records.append((seq, dep, __name, shape, begin, end))
            return output
        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record(); output = sub.custom_kernel(data); end.record(); end.synchronize()
    finally:
        for name, original in originals.items(): setattr(sub, name, original)
    return {
        "total_ms": float(begin.elapsed_time(end)),
        "checker": list(check_implementation(data, output)),
        "calls": [
            {"sequence": seq, "depth": dep, "name": name, "shape": shape,
             "milliseconds": float(a.elapsed_time(b))}
            for seq, dep, name, shape, a, b in sorted(records)
        ],
    }


def parent_call(data, candidate, direct_steps=23):
    with patched(candidate, direct_steps):
        return sub.custom_kernel(data)


def audit_parent(data, candidate, direct_steps=23):
    original_eigh = torch.linalg.eigh; fallbacks = []
    def traced(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 1024:
            fallbacks.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)
    torch.linalg.eigh = traced
    try:
        output = parent_call(data, candidate, direct_steps); torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, fallbacks


def raw_nearrank(data, candidate=True, direct_steps=23):
    """Return production/candidate before the outer n1024 certificate/repair."""
    with patched(candidate, direct_steps):
        return sub._nearrank1024_eigh(
            data, low_precision_projector=False, low_precision_sign=True
        )


def certificate_scores(data, output, matrix_scale):
    """Reproduce the source-locked nearrank outer certificate per row."""
    vectors, values = output
    n = data.shape[-1]
    gaps = (values[:, 1:] - values[:, :-1]).abs()
    relative_gap = torch.minimum(gaps[:, :-1], gaps[:, 1:]) / values[
        :, 1:-1
    ].abs().clamp_min(1.0e-30)
    indices = relative_gap[:, n // 4 - 1 :].topk(
        8, dim=1, largest=False
    ).indices + n // 4
    fixed = torch.arange(n // 4 - 4, n // 4 + 4, device=data.device)
    indices = torch.cat((indices, fixed[None].expand(data.shape[0], -1)), dim=1)
    selected_vectors = vectors.gather(
        2, indices[:, None, :].expand(-1, n, -1)
    )
    selected_values = values.gather(1, indices)
    residual = data @ selected_vectors - selected_vectors * selected_values[:, None, :]
    eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale.clamp_min(1.0e-30)
    eye = torch.eye(selected_vectors.shape[-1], device=data.device)
    orthogonality_score = (
        selected_vectors.mT @ selected_vectors - eye
    ).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale
    eps = torch.finfo(torch.float32).eps
    limits = {
        "eigen": 0.82 * 200.0 * n * eps,
        "orthogonality": 0.002,
        "ordering": 0.975 * 100.0 * n * eps,
    }
    safe = (
        (eigen_score <= limits["eigen"])
        & (orthogonality_score <= limits["orthogonality"])
        & (ordering_score <= limits["ordering"])
        & torch.isfinite(eigen_score)
        & torch.isfinite(orthogonality_score)
        & torch.isfinite(ordering_score)
    )
    return {
        "safe": safe,
        "eigen_score": eigen_score,
        "orthogonality_score": orthogonality_score,
        "ordering_score": ordering_score,
        "limits": limits,
    }


def paired_parent(data, pairs=16, direct_steps=23):
    samples = {"production_ms": [], "candidate_ms": []}; savings = []
    parent_call(data, False); parent_call(data, True, direct_steps); torch.cuda.synchronize()
    for iteration in range(pairs):
        order = (False, True) if iteration % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            clear_l2_cache(); begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
            begin.record(); output = parent_call(
                data, candidate, direct_steps
            ); end.record(); end.synchronize()
            value = float(begin.elapsed_time(end)); del output
            label = "candidate" if candidate else "production"
            samples[f"{label}_ms"].append(value); local[label] = value
        savings.append(local["production"] - local["candidate"])
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest_bytes(SOURCE_BYTES) != EXPECTED_HASH:
        raise RuntimeError("freeze hash mismatch")
    start = environment("start")
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    prewarm = sub.custom_kernel(data)
    prewarm_check = check_implementation(data, prewarm)
    if not prewarm_check[0]:
        raise RuntimeError(prewarm_check[1])
    torch.cuda.synchronize()
    profile = nested_profile(data)

    captured = {}
    original_split = sub.spectral_split_fast_cholesky
    def capture_split(matrix, *args, **kwargs):
        output = original_split(matrix, *args, **kwargs)
        if matrix.shape[-1] == 192 and "grandchildren" not in captured:
            captured["grandchildren"] = matrix.detach().clone()
        return output
    sub.spectral_split_fast_cholesky = capture_split
    original_positive = sub.nearrank_positive768_candidate
    def capture_positive(matrix, **kwargs):
        captured["positive"] = matrix.detach().clone()
        return original_positive(matrix, **kwargs)
    sub.nearrank_positive768_candidate = capture_positive
    try:
        warm = sub.custom_kernel(data); torch.cuda.synchronize()
    finally:
        sub.nearrank_positive768_candidate = original_positive
        sub.spectral_split_fast_cholesky = original_split
    warm_check = check_implementation(data, warm)
    grandchildren = captured["grandchildren"]; positive = captured["positive"]

    direct_output = direct192(grandchildren)
    direct_check = check_implementation(grandchildren, direct_output)
    direct_timing = measure(lambda: direct192(grandchildren), 7)
    production_stage = measure(
        lambda: ORIGINAL_POSITIVE(positive, split_fn=original_split, low_precision_sign=True), 5
    )
    candidate_stage = measure(
        lambda: candidate_positive(positive, split_fn=original_split, low_precision_sign=True), 5
    )

    production_output, production_fallbacks = audit_parent(data, False)
    candidate_output, candidate_fallbacks = audit_parent(data, True)
    production_check = check_implementation(data, production_output)
    candidate_check = check_implementation(data, candidate_output)
    finite = bool(torch.isfinite(candidate_output[0]).all().item())
    parent = None
    if candidate_check[0] and finite and production_fallbacks == candidate_fallbacks:
        parent = paired_parent(data, 16)
    rotations = []
    if parent is not None and parent["median_paired_saving_ms"] >= 2.0:
        for rotation in (17, 5907, 99173, 20260703):
            declared = _combine(770005, rotation)
            rotated = generate_input(
                60, 1024, 0, benchmark_input_seed(declared), "nearrank"
            )
            production_rotated_output, production_rotated_fallbacks = audit_parent(
                rotated, False
            )
            rotated_output, rotated_fallbacks = audit_parent(rotated, True)
            rotations.append({
                "rotation": rotation,
                "production_checker": list(
                    check_implementation(rotated, production_rotated_output)
                ),
                "production_fallbacks": production_rotated_fallbacks,
                "checker": list(check_implementation(rotated, rotated_output)),
                "fallbacks": rotated_fallbacks,
                "finite": bool(torch.isfinite(rotated_output[0]).all().item()),
                "added_fallback_count": max(
                    0,
                    len(rotated_fallbacks) - len(production_rotated_fallbacks),
                ),
            })
            del rotated, production_rotated_output, rotated_output
    rotations_safe = bool(
        rotations
        and all(row["checker"][0] and row["finite"]
                and row["added_fallback_count"] == 0
                for row in rotations)
    )
    result = {
        "experiment": "E838 nearrank positive768 direct-n192 third-level collapse",
        "measurement_source": str(FREEZE.relative_to(ROOT)) + "!submission.py",
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "warm_checker": list(warm_check),
        "prewarm_checker": list(prewarm_check),
        "profile": profile,
        "captured_shapes": {key: list(value.shape) for key, value in captured.items()},
        "candidate": {
            "description": "replace n192->2*n96 spectral split and n96 leaf with fixed CUDA n192 blocked-Householder/tridiagonal eigensolver",
            "not_repeated": ["direct system EVD", "low-degree median filter", "CQR retile"],
            "direct192_checker": list(direct_check),
            "direct192_timing": direct_timing,
            "production_positive_timing": production_stage,
            "candidate_positive_timing": candidate_stage,
            "positive_stage_saving_ms": production_stage["median_ms"] - candidate_stage["median_ms"],
        },
        "production_parent_checker": list(production_check),
        "candidate_parent_checker": list(candidate_check),
        "candidate_parent_finite": finite,
        "production_n1024_fallbacks": production_fallbacks,
        "candidate_n1024_fallbacks": candidate_fallbacks,
        "parent": parent,
        "rotations": rotations,
        "parent_saving_gate_ms": 2.0,
        "decision": (
            "GO" if parent is not None and parent["median_paired_saving_ms"] >= 2.0
            and rotations_safe
            else "NO_GO_PARENT_SAVING_OR_CORRECTNESS_GATE"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest_bytes(SOURCE_BYTES),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"profile_total={profile['total_ms']:.6f} checker={profile['checker'][0]}",
        f"direct192={direct_timing['median_ms']:.6f} checker={direct_check[0]}",
        f"positive production={production_stage['median_ms']:.6f} candidate={candidate_stage['median_ms']:.6f} saving={result['candidate']['positive_stage_saving_ms']:.6f}",
        f"parent check={candidate_check[0]} finite={finite} fallbacks={production_fallbacks}->{candidate_fallbacks}",
        f"parent={parent}", f"rotations={rotations}",
        f"decision={result['decision']}",
    ]
    for row in profile["calls"]:
        if row["depth"] <= 3:
            lines.append(f"{'  '*row['depth']}{row['name']} {row['shape']} {row['milliseconds']:.6f}ms")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
