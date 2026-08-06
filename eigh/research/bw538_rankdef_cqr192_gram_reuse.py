"""Profile rankdef CQR192 and test first-checkpoint Gram reuse.

At the root, the first CQR input is the leading 192 columns of an (up to
roundoff) symmetric projector P.  The route immediately computes P@P for the
next range applications.  Therefore the CQR Gram is the leading 192-square
block of that already-required operator.  A fixed n192 CUDA POTRF reads the
block directly from the n384 leading dimension, avoiding both the redundant
Gram GEMM and a compacting copy.  No checkpoint is deleted.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770003
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_CQR = sub._rankdef_cqr192


@functools.cache
def strided_potrf192_kernel():
    name = "bw538_rankdef_potrf192_from_n384_operator"
    source = (
        sub._N160_PACKED_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 192;", 1)
        .replace("potrf160_packed_shared_full_output", name, 1)
    )
    begin = source.index('extern "C" __global__ __launch_bounds__(256, 1)')
    end = source.index('extern "C" __global__ __launch_bounds__(256, 1)', begin + 1)
    source = source[:end]
    source = source.replace(
        "const float* source = gram + (long long)matrix_id * NN;",
        "const float* source = gram + (long long)matrix_id * 384 * 384;",
        1,
    )
    source = source.replace(
        "if (row >= column) factor[pidx(row, column)] = source[index];",
        "if (row >= column) factor[pidx(row, column)] = source[row * 384 + column];",
        1,
    )
    source = source.replace(
        "total += source[axis * N + axis];",
        "total += source[axis * 384 + axis];",
        1,
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def cqr192_from_operator(matrix: torch.Tensor, operator: torch.Tensor):
    lower = torch.empty(
        (matrix.shape[0], 192, 192),
        device=matrix.device,
        dtype=matrix.dtype,
    )
    strided_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (operator, lower, matrix.shape[0], 1.0e-6),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    return sub._rankdef_right_solve192(matrix, lower)


def make_candidate_root():
    source = inspect.getsource(ORIGINAL_ROOT)
    source = source.replace(
        "def _rankdef_positive384_root_split_one_sided(",
        "def bw538_rankdef_root_gram_reuse(",
        1,
    )
    old = '''    low = low_projector[:, :, :rank].contiguous()
    low = _rankdef_cqr192(
        low, ridge=1.0e-6, gram_precision="high"
    )
    operator = low_projector @ low_projector'''
    new = '''    low = low_projector[:, :, :rank].contiguous()
    operator = low_projector @ low_projector
    low = cqr192_from_operator(low, operator)'''
    if source.count(old) != 1:
        raise RuntimeError("root first-CQR template changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["cqr192_from_operator"] = cqr192_from_operator
    exec(source, namespace)
    return namespace["bw538_rankdef_root_gram_reuse"]


CANDIDATE_ROOT = make_candidate_root()


@contextmanager
def patched_root(candidate: bool):
    sub._rankdef_positive384_root_split_one_sided = (
        CANDIDATE_ROOT if candidate else ORIGINAL_ROOT
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT


@contextmanager
def capture_root_assets(storage: dict):
    original_projector = sub._e483_half_sign_projector
    original_cqr = sub._rankdef_cqr192
    original_normalize = sub.normalize_columns_

    def projector(sign):
        output = original_projector(sign)
        if tuple(output.shape[1:]) == (384, 384):
            storage["projector"] = output.detach().clone()
        return output

    def cqr(matrix, **kwargs):
        if tuple(matrix.shape[1:]) == (384, 192):
            storage.setdefault("cqr_inputs", []).append(matrix.detach().clone())
        return original_cqr(matrix, **kwargs)

    def normalize(matrix, **kwargs):
        if tuple(matrix.shape[1:]) == (384, 192):
            storage.setdefault("normalize_inputs", []).append(matrix.detach().clone())
        return original_normalize(matrix, **kwargs)

    sub._e483_half_sign_projector = projector
    sub._rankdef_cqr192 = cqr
    sub.normalize_columns_ = normalize
    try:
        yield
    finally:
        sub._e483_half_sign_projector = original_projector
        sub._rankdef_cqr192 = original_cqr
        sub.normalize_columns_ = original_normalize


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def median_timing(function, repeats=16, warmups=3):
    for _ in range(warmups):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        value, _ = elapsed(function)
        samples.append(value)
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def profile_cqr_calls(assets: dict):
    calls = []
    for index, matrix in enumerate(assets["cqr_inputs"]):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        gram = matrix.mT @ matrix
        torch.set_float32_matmul_precision(previous)
        lower = torch.empty_like(gram)
        sub._rankdef_potrf192_kernel().launch(
            (matrix.shape[0], 1, 1),
            (256, 1, 1),
            (gram, lower, matrix.shape[0], 1.0e-6),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )

        def gram_phase():
            old = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("high")
            output = matrix.mT @ matrix
            torch.set_float32_matmul_precision(old)
            return output

        def potrf_phase():
            output = torch.empty_like(gram)
            sub._rankdef_potrf192_kernel().launch(
                (matrix.shape[0], 1, 1),
                (256, 1, 1),
                (gram, output, matrix.shape[0], 1.0e-6),
                shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
            )
            return output

        inclusive = median_timing(
            lambda: ORIGINAL_CQR(matrix, ridge=1.0e-6, gram_precision="high")
        )
        gram_record = median_timing(gram_phase)
        potrf = median_timing(potrf_phase)
        trsm = median_timing(lambda: sub._rankdef_right_solve192(matrix, lower))
        subphase_sum = (
            gram_record["median_ms"] + potrf["median_ms"] + trsm["median_ms"]
        )
        calls.append({
            "call": index,
            "batch": matrix.shape[0],
            "rows": matrix.shape[1],
            "rank": matrix.shape[2],
            "inclusive": inclusive,
            "gram": gram_record,
            "potrf": potrf,
            "trsm": trsm,
            "exclusive_python_allocation_precision_ms": (
                inclusive["median_ms"] - subphase_sum
            ),
        })
    normalizations = []
    for index, matrix in enumerate(assets["normalize_inputs"]):
        normalizations.append({
            "call": index,
            "batch": matrix.shape[0],
            "rows": matrix.shape[1],
            "rank": matrix.shape[2],
            "timing": median_timing(lambda m=matrix: sub.normalize_columns_(m)),
        })
    return {"cqr192": calls, "normalization": normalizations}


@torch.no_grad()
def stage_ab(assets: dict, pairs=32):
    matrix = assets["cqr_inputs"][0]
    projector = assets["projector"]
    operator = projector @ projector
    baseline_output = ORIGINAL_CQR(
        matrix, ridge=1.0e-6, gram_precision="high"
    )
    candidate_output = cqr192_from_operator(matrix, operator)
    difference = (baseline_output - candidate_output).abs()
    gram_baseline = baseline_output.mT @ baseline_output
    gram_candidate = candidate_output.mT @ candidate_output
    identity = torch.eye(192, device=matrix.device)
    numerical = {
        "max_abs_difference": float(difference.max()),
        "rms_difference": float(difference.square().mean().sqrt()),
        "baseline_orthogonality_max": float((gram_baseline - identity).abs().max()),
        "candidate_orthogonality_max": float((gram_candidate - identity).abs().max()),
        "projector_asymmetry_max": float((projector - projector.mT).abs().max()),
    }
    for candidate in (False, True, True, False):
        (cqr192_from_operator(matrix, operator) if candidate else
         ORIGINAL_CQR(matrix, ridge=1.0e-6, gram_precision="high"))
    samples = {"baseline": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        arms = (("baseline", False), ("candidate", True))
        if pair & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            clear_l2_cache()
            value, _ = elapsed(
                lambda candidate=candidate: (
                    cqr192_from_operator(matrix, operator)
                    if candidate
                    else ORIGINAL_CQR(matrix, ridge=1.0e-6, gram_precision="high")
                )
            )
            samples[name].append(value)
            local[name] = value
        deltas.append(local["candidate"] - local["baseline"])
    baseline = statistics.median(samples["baseline"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples": samples,
        "paired_deltas_ms": deltas,
        "numerical": numerical,
    }


@torch.no_grad()
def raw(data, candidate: bool):
    with patched_root(candidate):
        return sub._rankdef_eigh_512_guarded(data)


@torch.no_grad()
def parent(data, candidate: bool):
    with patched_root(candidate):
        return sub.custom_kernel(data)


def paired_parent(data, pairs=32):
    for candidate in (False, True, True, False):
        parent(data, candidate)
    samples = {"baseline": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        arms = (("baseline", False), ("candidate", True))
        if pair & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            clear_l2_cache()
            value, _ = elapsed(lambda candidate=candidate: parent(data, candidate))
            samples[name].append(value)
            local[name] = value
        deltas.append(local["candidate"] - local["baseline"])
        print("parent", pair, local, flush=True)
    baseline = statistics.median(samples["baseline"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "baseline_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-repeats", type=int, default=12)
    parser.add_argument("--stage-pairs", type=int, default=32)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "bw538_rankdef_cqr192_gram_reuse.json",
    )
    args = parser.parse_args()
    sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"submission changed: {sha}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")
    data = generate_input(640, 512, 0, ACTUAL_SEED, "rankdef")

    assets = {}
    with capture_root_assets(assets):
        sub.custom_kernel(data)
    if len(assets.get("cqr_inputs", [])) != 3:
        raise RuntimeError(f"expected three root CQR calls, got {assets.keys()}")
    profile = profile_cqr_calls(assets)
    stage = stage_ab(assets, args.stage_pairs)
    stage_gate = bool(
        stage["improvement_fraction"] >= 0.10
        and stage["paired_delta_median_ms"] < 0.0
        and stage["candidate_faster_pairs"] >= 0.75 * args.stage_pairs
    )

    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": DECLARED_SEED, "actual": ACTUAL_SEED},
        "prior_art": {
            "E478": "WMMA TRSM96/128/192 regressed 1.02%-16.7%; closed",
            "E489": "half2 TRSM regressed; closed",
            "E222_E488": "checkpoint deletion triggers fallback/failure; closed",
            "E480": "sign/range trade saved only 0.273%; below parent gate",
            "packed_factor": "BW428/BW461 regressed 2.4%-4.2%; closed",
        },
        "profile": profile,
        "stage_ab": stage,
        "stage_gate_ge_10pct": stage_gate,
        "raw": None,
        "parent_ab": None,
        "rotations": [],
        "submission_modified": False,
    }
    if stage_gate:
        raw_output = raw(data, True)
        raw_check = check_implementation(data, raw_output)
        result["raw"] = {"checker": raw_check}
        if raw_check[0]:
            parent_output = parent(data, True)
            parent_check = check_implementation(data, parent_output)
            result["raw"]["complete_parent_checker"] = parent_check
            if parent_check[0]:
                result["parent_ab"] = paired_parent(data, args.parent_pairs)
                parent_gate = (
                    result["parent_ab"]["improvement_fraction"] >= 0.005
                    and result["parent_ab"]["candidate_faster_pairs"] >= 0.75 * args.parent_pairs
                )
                if parent_gate:
                    for global_seed in ROTATIONS:
                        seed = _combine(DECLARED_SEED, global_seed)
                        local = generate_input(640, 512, 0, seed, "rankdef")
                        baseline_ms, _ = elapsed(lambda: parent(local, False))
                        candidate_ms, output = elapsed(lambda: parent(local, True))
                        result["rotations"].append({
                            "global_seed": global_seed,
                            "combined_seed": seed,
                            "baseline_ms": baseline_ms,
                            "candidate_ms": candidate_ms,
                            "saving_ms": baseline_ms - candidate_ms,
                            "checker": check_implementation(local, output),
                        })
                    result["decision"] = (
                        "promote"
                        if all(row["checker"][0] for row in result["rotations"])
                        else "close: rotation correctness"
                    )
                else:
                    result["decision"] = "close: parent improvement below 0.5%"
            else:
                result["decision"] = "close: complete parent checker"
        else:
            result["decision"] = "close: raw checker"
    else:
        result["decision"] = "close: isolated first-CQR stage below 10%"

    final_sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during run: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "profile_medians": [{
            name: row[name]["median_ms"] if isinstance(row[name], dict) else row[name]
            for name in ("call", "inclusive", "gram", "potrf", "trsm")
        } for row in profile["cqr192"]],
        "normalization_ms": [row["timing"]["median_ms"] for row in profile["normalization"]],
        "stage": {key: value for key, value in stage.items() if key not in ("samples", "paired_deltas_ms")},
        "raw": result["raw"],
        "parent_ab": None if result["parent_ab"] is None else {
            key: value for key, value in result["parent_ab"].items()
            if key not in ("samples", "paired_deltas_ms")
        },
        "rotations": result["rotations"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
