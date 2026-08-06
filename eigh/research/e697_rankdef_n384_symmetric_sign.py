"""Research-only n384 upper-tile symmetric FP16 sign recurrence."""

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
import threading
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e706_rankdef_root_sign4 as mask_utils
from utils import clear_l2_cache


PREVIOUS_ATTRIBUTION_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
EXPECTED_GPU_UUID = "GPU-b93c7d61-b899-bd80-69d8-ac05cd731b08"
RESULT_PATH = ROOT / "results/e697_rankdef_n384_symmetric_sign.json"
ROTATIONS = (17, 5907, 99173, 20260703)
SIGN_PAIRS = 24
ROOT_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def symmetric_sign384(sign: torch.Tensor, steps: int) -> torch.Tensor:
    if sign.dtype != torch.float16 or sign.shape[-2:] != (384, 384):
        raise ValueError("E697 requires FP16 [...,384,384] state")
    grid = (sign.shape[0], 21, 1)
    square = torch.empty_like(sign)
    buffer = torch.empty_like(sign)
    for _ in range(steps):
        sub._e202_n352_symmetric_square_kernel[grid](
            sign,
            square,
            n=384,
            block=64,
            num_warps=4,
            num_stages=1,
        )
        sub._e202_n352_symmetric_sign_update_kernel[grid](
            sign,
            square,
            buffer,
            n=384,
            block=64,
            num_warps=4,
            num_stages=1,
        )
        sign, buffer = buffer, sign
    return sign


@torch.no_grad()
def baseline_sign384(sign: torch.Tensor, steps: int) -> torch.Tensor:
    for _ in range(steps):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(
            sign, sign, square, beta=1.5, alpha=-0.5
        )
    return sign


def build_candidate_root():
    source = inspect.getsource(ORIGINAL_ROOT).replace(
        "def _rankdef_positive384_root_split_one_sided(",
        "def _e697_rankdef_positive384_root_symmetric_sign(",
        1,
    )
    old = """    for _ in range(5):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(
            sign, sign, square, beta=1.5, alpha=-0.5
        )
"""
    if source.count(old) != 1:
        raise RuntimeError("rankdef n384 sign recurrence anchor changed")
    source = source.replace(
        old, "    sign = symmetric_sign384(sign, 5)\n", 1
    )
    namespace = dict(sub.__dict__)
    namespace["symmetric_sign384"] = symmetric_sign384
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e697_rankdef_positive384_root_symmetric_sign"]


CANDIDATE_ROOT = build_candidate_root()


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return (
        generate_input(
            640, 512, 0, benchmark_input_seed(declared), "rankdef"
        ),
        declared,
    )


@contextlib.contextmanager
def patched_root(candidate: bool):
    sub._rankdef_positive384_root_split_one_sided = (
        CANDIDATE_ROOT if candidate else ORIGINAL_ROOT
    )
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT


@torch.no_grad()
def parent(matrix, candidate: bool):
    with patched_root(candidate):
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
        del output
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
    if len(captured) != 1:
        raise RuntimeError(f"positive384 capture mismatch: {len(captured)}")
    return captured[0]


def sign_input(projected):
    batch, n, _ = projected.shape
    eye = torch.eye(
        n, device=projected.device, dtype=projected.dtype
    ).expand(batch, -1, -1)
    trace_center = projected.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    ratio = 10.0 ** (1.0 / 383.0)
    mean = 0.1 * (ratio**384 - 1.0) / (
        (ratio - 1.0) * 384.0
    )
    scale = trace_center / mean
    lower = 0.1 * scale
    upper = scale
    center = 0.8081902783518025 * trace_center
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    return (
        (projected - center[:, None, None] * eye)
        / radius[:, None, None]
    ).to(torch.float16)


def indices(mask):
    return torch.nonzero(mask, as_tuple=False)[:, 0].cpu().tolist()


@torch.no_grad()
def parent_with_masks(matrix, candidate: bool):
    positive_masks = []
    outer_masks = []

    def positive(projected):
        output = ORIGINAL_POSITIVE(projected)
        positive_masks.append(
            mask_utils.positive_fallback_mask(
                projected, output[0], output[1]
            ).detach().clone()
        )
        return output

    def certificate(data, vectors, values, matrix_scale=None):
        outer_masks.append(
            mask_utils.outer_repair_mask(
                data, vectors, values, matrix_scale
            ).detach().clone()
        )
        return ORIGINAL_CERTIFICATE(
            data, vectors, values, matrix_scale
        )

    sub._rankdef_positive384_fast = positive
    sub._e204_certify_rankdef512_output = certificate
    try:
        with patched_root(candidate):
            output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
        sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
    if len(positive_masks) != 1 or len(outer_masks) != 1:
        raise RuntimeError(
            f"mask capture mismatch positive={len(positive_masks)} "
            f"outer={len(outer_masks)}"
        )
    return output, positive_masks[0], outer_masks[0]


def check(matrix, output):
    checked = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(checked[0]), checked[1]],
        "all_finite": finite,
        "passed": bool(checked[0] and finite),
    }


def association_record(baseline, candidate):
    delta = (baseline.float() - candidate.float()).abs()
    diagonal_rows = []
    diagonal_mask = torch.zeros(
        (384, 384), device=baseline.device, dtype=torch.bool
    )
    for tile in range(6):
        begin = tile * 64
        end = begin + 64
        diagonal_mask[begin:end, begin:end] = True
        base_tile = baseline[:, begin:end, begin:end].float()
        candidate_tile = candidate[:, begin:end, begin:end].float()
        diagonal_rows.append(
            {
                "tile": tile,
                "baseline_symmetry_max": float(
                    (base_tile - base_tile.mT).abs().amax().item()
                ),
                "candidate_symmetry_max": float(
                    (candidate_tile - candidate_tile.mT).abs().amax().item()
                ),
                "association_max_abs": float(
                    (base_tile - candidate_tile).abs().amax().item()
                ),
            }
        )
    return {
        "bitwise_equal": bool(torch.equal(baseline, candidate)),
        "max_abs": float(delta.amax().item()),
        "mean_abs": float(delta.mean().item()),
        "diagonal_tiles_max_abs": float(
            delta[:, diagonal_mask].amax().item()
        ),
        "off_diagonal_tiles_max_abs": float(
            delta[:, ~diagonal_mask].amax().item()
        ),
        "baseline_global_symmetry_max": float(
            (baseline.float() - baseline.float().mT).abs().amax().item()
        ),
        "candidate_global_symmetry_max": float(
            (candidate.float() - candidate.float().mT).abs().amax().item()
        ),
        "candidate_finite": bool(torch.isfinite(candidate).all().item()),
        "diagonal_tiles": diagonal_rows,
    }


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
        output = function()
        del output
    torch.cuda.synchronize()
    old, new, savings, orders = [], [], [], []
    for pair_index in range(pairs):
        arms = (("production", production), ("candidate", candidate))
        if pair_index % 2:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        old.append(row["production"])
        new.append(row["candidate"])
        savings.append(row["production"] - row["candidate"])
        orders.append(",".join(name for name, _ in arms))
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
        watchdog(result, f"{label}_{pair_index + 1}")
        if pair_index % 8 == 7:
            foreign = foreign_gpu_processes()
            if foreign:
                raise RuntimeError(f"GPU1 lost exclusivity during {label}: {foreign}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
        "orders": orders,
    }


def foreign_gpu_processes():
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        fields = [item.strip() for item in line.split(",", 3)]
        if len(fields) == 4 and fields[0] == EXPECTED_GPU_UUID:
            if int(fields[1]) != os.getpid():
                rows.append(fields)
    return rows


def environment_audit(stage):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("E697 requires CUDA_VISIBLE_DEVICES=1")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = "GPU-" + str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU at {stage}: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}")
    foreign = foreign_gpu_processes()
    if foreign:
        raise RuntimeError(f"GPU1 not exclusive at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def watchdog(result, stage):
    observed = source_hash()
    drift = result.get("continuous_hash_drift", [])
    result.setdefault("hash_watchdog", []).append(
        {
            "stage": stage,
            "sha256": observed,
            "matches": observed == EXPECTED_HASH,
            "continuous_drift_seen": bool(drift),
        }
    )
    if observed != EXPECTED_HASH or drift:
        raise RuntimeError(
            f"submission.py drift at {stage}: observed={observed}, drift={drift}"
        )


@torch.no_grad()
def main():
    result = {
        "experiment": "E697 rankdef n384 upper-tile symmetric sign",
        "expected_submission_sha256": EXPECTED_HASH,
        "hash_transition": {
            "previous_attribution_sha256": PREVIOUS_ATTRIBUTION_HASH,
            "current_sha256": EXPECTED_HASH,
            "intervening_changes": (
                "E692 dense2048 no-Rayleigh and E708 pure dense1024 child "
                "complete-QR; neither overlaps rankdef positive384 root"
            ),
        },
        "submission_modified": False,
        "candidate": {
            "n": 384,
            "dtype": "float16 state / float32 accumulation",
            "block": 64,
            "tile_grid": "6x6 upper triangle",
            "computed_tiles": 21,
            "tail_tile": False,
            "steps": 5,
            "polynomial": "1.5 X - 0.5 X X^2",
            "scope": "_rankdef_positive384_root_split_one_sided sign only",
        },
        "continuous_hash_drift": [],
        "decision": "RUNNING",
    }
    stop = threading.Event()

    def continuous_watchdog():
        while not stop.wait(0.25):
            try:
                observed = source_hash()
            except Exception as exc:
                result["continuous_hash_drift"].append(
                    {"error": repr(exc), "time": time.time()}
                )
                return
            if observed != EXPECTED_HASH:
                result["continuous_hash_drift"].append(
                    {"sha256": observed, "time": time.time()}
                )
                return

    thread = threading.Thread(target=continuous_watchdog, daemon=True)
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit("before")
        thread.start()
        actual, actual_declared = matrix_for(None)
        projected = capture_projected(actual)
        sign = sign_input(projected)
        result["projected_shape"] = list(projected.shape)
        result["sign_shape"] = list(sign.shape)

        baseline_one = baseline_sign384(sign.clone(), 1)
        candidate_one = symmetric_sign384(sign.clone(), 1)
        baseline_five = baseline_sign384(sign.clone(), 5)
        candidate_five = symmetric_sign384(sign.clone(), 5)
        torch.cuda.synchronize()
        result["association_error"] = {
            "one_step": association_record(baseline_one, candidate_one),
            "five_steps": association_record(baseline_five, candidate_five),
        }
        watchdog(result, "association")

        result["screens"] = []
        screen_passed = True
        for rotation in (None, *ROTATIONS):
            if rotation is None:
                matrix, declared = actual, actual_declared
            else:
                matrix, declared = matrix_for(rotation)
            production, prod_positive, prod_outer = parent_with_masks(
                matrix, False
            )
            candidate, cand_positive, cand_outer = parent_with_masks(
                matrix, True
            )
            production_check = check(matrix, production)
            candidate_check = check(matrix, candidate)
            positive_equal = bool(torch.equal(prod_positive, cand_positive))
            outer_equal = bool(torch.equal(prod_outer, cand_outer))
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "production": production_check,
                "candidate": candidate_check,
                "production_positive_fallback_indices": indices(prod_positive),
                "candidate_positive_fallback_indices": indices(cand_positive),
                "positive_fallback_mask_equal": positive_equal,
                "production_outer_repair_indices": indices(prod_outer),
                "candidate_outer_repair_indices": indices(cand_outer),
                "outer_repair_mask_equal": outer_equal,
            }
            row["passed"] = bool(
                production_check["passed"]
                and candidate_check["passed"]
                and positive_equal
                and outer_equal
            )
            screen_passed &= row["passed"]
            result["screens"].append(row)
            print(
                f"screen rotation={rotation} passed={row['passed']} "
                f"strict={candidate_check['passed']} "
                f"positive_equal={positive_equal} outer_equal={outer_equal}",
                flush=True,
            )
            watchdog(result, f"screen_{rotation}")
            del production, candidate
            if rotation is not None:
                del matrix
        result["actual_plus_four_strict_finite_masks"] = screen_passed

        result["sign24"] = paired(
            lambda: baseline_sign384(sign.clone(), 5),
            lambda: symmetric_sign384(sign.clone(), 5),
            SIGN_PAIRS,
            "sign24",
            result,
        )
        result["root24"] = paired(
            lambda: ORIGINAL_ROOT(projected),
            lambda: CANDIDATE_ROOT(projected),
            ROOT_PAIRS,
            "root24",
            result,
        )
        result["parent32"] = paired(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent32",
            result,
        )
        parent_stats = result["parent32"]
        result["gate"] = {
            "actual_plus_four_strict_finite_masks": screen_passed,
            "parent_paired_saving_at_least_0_5ms": (
                parent_stats["paired_saving_median_ms"] >= 0.5
            ),
            "parent_wins_at_least_24_of_32": (
                parent_stats["candidate_faster_pairs"] >= 24
            ),
        }
        result["decision"] = (
            "PROMOTE_RANKDEF_ROOT_SYMMETRIC_SIGN"
            if all(result["gate"].values())
            else "NO_GO"
        )
        result["mixed512_six_step_followup"] = (
            "not run; rankdef parent is the primary gate"
        )
        watchdog(result, "post")
        result["environment_after"] = environment_audit("after")
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        stop.set()
        if thread.is_alive():
            thread.join(timeout=1.0)
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_ROOT
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
        sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
        result["submission_sha256_at_write"] = source_hash()
        RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "association_error": result.get("association_error"),
                    "screen_passed": result.get(
                        "actual_plus_four_strict_finite_masks"
                    ),
                    "sign24": result.get("sign24"),
                    "root24": result.get("root24"),
                    "parent32": result.get("parent32"),
                    "gate": result.get("gate"),
                    "hash": result["submission_sha256_at_write"],
                    "result": str(RESULT_PATH),
                },
                indent=2,
            ),
            flush=True,
        )
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
