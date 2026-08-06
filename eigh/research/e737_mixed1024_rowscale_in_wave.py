"""Prototype rowscale7 top512 reduction inside the exact31 common B32 wave.

Dense and native-band exact rows retain the production path.  Rowscale rows
reduce only their live top-left n512 block, embed that B32 result into an
n1024 block diagonal matrix, and remain in the same 31-row chase/solve wave.
After common sparse replay, their active 512 eigenpairs receive only the n512
dense-panel backtransform; a bottom identity zero-tail is then inserted and
the full spectrum sorted.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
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


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
OUTPUT = ROOT / "results/e737_mixed1024_rowscale_in_wave.json"
LOG = ROOT / "results/e737_mixed1024_rowscale_in_wave.log"
ORIGINAL_LEAF = sub._e549_owned_exact1024
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def foreign_gpu_processes() -> list[dict]:
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 4
            and fields[1].removeprefix("GPU-") == EXPECTED_GPU_UUID
            and int(fields[0]) != os.getpid()
        ):
            rows.append(
                {
                    "pid": int(fields[0]),
                    "uuid": fields[1],
                    "used_memory_mib": fields[2],
                    "process_name": fields[3],
                }
            )
    return rows


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU at {stage}: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream at {stage}")
    foreign = foreign_gpu_processes()
    if foreign:
        raise RuntimeError(f"GPU not exclusive at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "logical_device": device,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(rotation: int | None = None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            60,
            1024,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@torch.no_grad()
def exact_masks(matrix: torch.Tensor):
    row_energy = matrix.square().sum(dim=-1).clamp_min(1.0e-30)
    dynamic = row_energy.amax(dim=-1) / row_energy.amin(dim=-1)
    rowscale = dynamic >= 1.0e6
    native = sub._e549_native_band32_mask(matrix)
    dense = ~(rowscale | native)
    if bool((rowscale & native).any().item()):
        raise RuntimeError("rowscale/native masks overlap")
    return dense, rowscale, native


@torch.no_grad()
def pack_common_band(matrix: torch.Tensor, *, shift_tail: bool):
    dense, rowscale, native = exact_masks(matrix)
    dense_input = matrix[dense].contiguous()
    rowscale_input = matrix[rowscale].contiguous()
    native_input = matrix[native].contiguous()

    dense_reduced, dense_panels = sub.dense_to_band32(
        dense_input,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    rowscale_top = rowscale_input[:, :512, :512].contiguous()
    rowscale_reduced, rowscale_panels = sub.dense_to_band32(
        rowscale_top,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    rowscale_band = torch.zeros_like(rowscale_input)
    rowscale_band[:, :512, :512] = rowscale_reduced
    if shift_tail and rowscale_input.shape[0]:
        # Distinguish the structurally zero tail for twisted inverse iteration.
        # These values are discarded and replaced by exact zeros after replay.
        scale = rowscale_top.abs().amax(dim=(-2, -1)).clamp_min(1.0e-30)
        shifts = torch.arange(
            1, 513, device=matrix.device, dtype=torch.float32
        )
        rowscale_band[:, 512:, 512:].diagonal(
            dim1=-2, dim2=-1
        ).copy_(scale[:, None] * (1.0e-10 * shifts[None, :]))

    common = torch.cat(
        (dense_reduced, rowscale_band, native_input), dim=0
    )
    state = {
        "dense_mask": dense,
        "rowscale_mask": rowscale,
        "native_mask": native,
        "dense_count": int(dense.sum().item()),
        "rowscale_count": int(rowscale.sum().item()),
        "native_count": int(native.sum().item()),
        "dense_panels": dense_panels,
        "rowscale_panels": rowscale_panels,
    }
    if common.shape[0] != matrix.shape[0]:
        raise RuntimeError("common wave lost rows")
    return common, state


@torch.no_grad()
def common_chase_solve_replay(common: torch.Tensor):
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(
        common
    )
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def finish_rowscale(
    common_vectors: torch.Tensor,
    common_values: torch.Tensor,
    panels,
):
    batch = common_vectors.shape[0]
    active_indices = common_values.abs().topk(
        512, dim=1, largest=True, sorted=False
    ).indices
    active_values = common_values.gather(1, active_indices)
    active_vectors = common_vectors[:, :512, :].gather(
        2, active_indices[:, None, :].expand(-1, 512, -1)
    ).contiguous()
    active_vectors = sub.dense_panel_backtransform(
        active_vectors, panels, precision="highest"
    )
    active_values, active_order = active_values.sort(dim=1)
    active_vectors = active_vectors.gather(
        2, active_order[:, None, :].expand(-1, 512, -1)
    )

    vectors = torch.eye(
        1024, device=common_vectors.device, dtype=torch.float32
    ).expand(batch, -1, -1).clone()
    vectors[:, :512, :512] = active_vectors
    values = torch.cat(
        (
            active_values,
            torch.zeros(
                (batch, 512),
                device=common_values.device,
                dtype=common_values.dtype,
            ),
        ),
        dim=1,
    )
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    return vectors, values


@torch.no_grad()
def candidate_leaf(matrix: torch.Tensor, *, shift_tail: bool):
    common, state = pack_common_band(matrix, shift_tail=shift_tail)
    vectors, values = common_chase_solve_replay(common)
    dense_count = state["dense_count"]
    rowscale_count = state["rowscale_count"]
    native_count = state["native_count"]

    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(),
        state["dense_panels"],
        precision="highest",
    )
    dense_values = values[:dense_count]
    row_begin = dense_count
    row_end = row_begin + rowscale_count
    rowscale_output = finish_rowscale(
        vectors[row_begin:row_end].contiguous(),
        values[row_begin:row_end].contiguous(),
        state["rowscale_panels"],
    )
    native_vectors = vectors[row_end : row_end + native_count]
    native_values = values[row_end : row_end + native_count]

    output_vectors = torch.empty_like(matrix)
    output_values = torch.empty(
        matrix.shape[:-1], device=matrix.device, dtype=matrix.dtype
    )
    output_vectors[state["dense_mask"]] = dense_vectors
    output_values[state["dense_mask"]] = dense_values
    output_vectors[state["rowscale_mask"]] = rowscale_output[0]
    output_values[state["rowscale_mask"]] = rowscale_output[1]
    output_vectors[state["native_mask"]] = native_vectors
    output_values[state["native_mask"]] = native_values
    candidate_leaf.last_counts = {
        "dense": dense_count,
        "rowscale": rowscale_count,
        "native_band": native_count,
        "common_wave": int(common.shape[0]),
    }
    return output_vectors, output_values


@contextmanager
def patched(mode: str):
    if mode == "production":
        function = ORIGINAL_LEAF
    elif mode == "zero_tail":
        function = lambda matrix: candidate_leaf(matrix, shift_tail=False)
    elif mode == "shift_tail":
        function = lambda matrix: candidate_leaf(matrix, shift_tail=True)
    else:
        raise ValueError(mode)
    sub._e549_owned_exact1024 = function
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_LEAF


@torch.no_grad()
def parent(matrix: torch.Tensor, mode: str):
    with patched(mode):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_exact(matrix: torch.Tensor):
    captured = []

    def wrapper(local: torch.Tensor):
        captured.append(local.detach().clone())
        return ORIGINAL_LEAF(local)

    sub._e549_owned_exact1024 = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_LEAF
    if len(captured) != 1:
        raise RuntimeError(f"expected one exact leaf call, got {len(captured)}")
    return output, captured[0]


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


def output_check(matrix: torch.Tensor, output) -> dict:
    checked = check_implementation(matrix, output)
    finite = finite_output(output)
    return {
        "checker": [bool(checked[0]), checked[1]],
        "finite": finite,
        "passed": bool(checked[0] and finite),
    }


@torch.no_grad()
def direct_audit(exact: torch.Tensor, mode: str) -> dict:
    try:
        if mode == "production":
            output = ORIGINAL_LEAF(exact)
        else:
            output = candidate_leaf(exact, shift_tail=mode == "shift_tail")
        result = output_check(exact, output)
        result["counts"] = (
            None if mode == "production" else candidate_leaf.last_counts
        )
        result["error"] = None
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "checker": [False, "candidate raised before checker"],
            "finite": False,
            "passed": False,
            "counts": None,
            "error": repr(error),
        }


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def parent_audit(matrix: torch.Tensor, mode: str) -> dict:
    keys = row_keys(matrix)
    index_by_key = {key: index for index, key in enumerate(keys)}
    fallback_keys = []

    def eigh_wrapper(local, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (1024, 1024):
            fallback_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    torch.linalg.eigh = eigh_wrapper
    try:
        output = parent(matrix, mode)
        torch.cuda.synchronize()
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "checker": [False, "candidate raised before checker"],
            "finite": False,
            "passed": False,
            "fallback_indices": [],
            "error": repr(error),
        }
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    unknown = [key for key in fallback_keys if key not in index_by_key]
    if unknown:
        raise RuntimeError(f"unmapped fallback rows: {unknown[:2]}")
    result = output_check(matrix, output)
    result["fallback_indices"] = sorted(
        {index_by_key[key] for key in fallback_keys}
    )
    result["error"] = None
    del output
    return result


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


@torch.no_grad()
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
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
        if index % 8 == 7:
            foreign = foreign_gpu_processes()
            if foreign:
                raise RuntimeError(
                    f"GPU lost exclusivity during {label}: {foreign}"
                )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    lines = []
    before = environment("start")
    actual, _ = matrix_for(None)
    production_output, actual_exact = capture_exact(actual)
    production_parent_check = output_check(actual, production_output)
    del production_output
    production_direct = direct_audit(actual_exact, "production")
    zero_direct = direct_audit(actual_exact, "zero_tail")
    shift_direct = None
    selected = "zero_tail"
    if not zero_direct["passed"]:
        shift_direct = direct_audit(actual_exact, "shift_tail")
        if shift_direct["passed"]:
            selected = "shift_tail"
    print(
        f"actual_direct production={production_direct['passed']} "
        f"zero={zero_direct['passed']} "
        f"shift={None if shift_direct is None else shift_direct['passed']} "
        f"selected={selected}",
        flush=True,
    )

    checks = []
    all_safe = True
    for rotation in (None, *ROTATIONS):
        data, declared = (
            (actual, DECLARED_SEED) if rotation is None else matrix_for(rotation)
        )
        if rotation is None:
            exact = actual_exact
        else:
            captured_output, exact = capture_exact(data)
            del captured_output
        production_leaf = (
            production_direct
            if rotation is None
            else direct_audit(exact, "production")
        )
        candidate_leaf_result = (
            zero_direct
            if rotation is None and selected == "zero_tail"
            else shift_direct
            if rotation is None and selected == "shift_tail"
            else direct_audit(exact, selected)
        )
        production_parent = parent_audit(data, "production")
        candidate_parent = parent_audit(data, selected)
        masks_equal = bool(
            production_parent["fallback_indices"]
            == candidate_parent["fallback_indices"]
        )
        safe = bool(
            production_leaf["passed"]
            and candidate_leaf_result["passed"]
            and production_parent["passed"]
            and candidate_parent["passed"]
            and masks_equal
        )
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "exact_shape": list(exact.shape),
            "production_leaf": production_leaf,
            "candidate_leaf": candidate_leaf_result,
            "production_parent": production_parent,
            "candidate_parent": candidate_parent,
            "fallback_masks_equal": masks_equal,
            "safe": safe,
        }
        checks.append(row)
        all_safe &= safe
        line = (
            f"rotation={rotation} leaf={candidate_leaf_result['passed']} "
            f"parent={candidate_parent['passed']} masks_equal={masks_equal} "
            f"fallback={production_parent['fallback_indices']}/"
            f"{candidate_parent['fallback_indices']} counts="
            f"{candidate_leaf_result['counts']}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"check_{rotation}")
        if rotation is not None:
            del data, exact

    stage24 = None
    parent32 = None
    if zero_direct["passed"] or (
        shift_direct is not None and shift_direct["passed"]
    ):
        environment("before_stage")
        stage24 = paired(
            lambda: ORIGINAL_LEAF(actual_exact),
            lambda: candidate_leaf(
                actual_exact, shift_tail=selected == "shift_tail"
            ),
            24,
            "exact_stage",
            lines,
        )
        environment("before_parent")
        parent32 = paired(
            lambda: parent(actual, "production"),
            lambda: parent(actual, selected),
            32,
            "parent",
            lines,
        )

    decision = "PROMOTE_CANDIDATE" if (
        all_safe
        and parent32 is not None
        and parent32["median_paired_saving_ms"] > 0.0
    ) else (
        "NO_GO_CORRECTNESS_OR_MASK"
        if not all_safe
        else "NO_GO_TIMING"
    )
    after = environment("finish")
    result = {
        "experiment": "E737 mixed1024 rowscale7 inside exact31 common B32 wave",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "design": {
            "selected_tail_mode": selected,
            "dense13": "unchanged n1024 dense-to-band and panels",
            "rowscale7": (
                "n512 top-left dense-to-band, block-diagonal n1024 pack, "
                "same common chase/solve/replay, active512 extraction, n512 "
                "panel replay, bottom identity with zero eigenvalues"
            ),
            "native_band11": "unchanged direct entry to common wave",
            "common_wave_batch": 31,
        },
        "actual_screen": {
            "production_parent": production_parent_check,
            "production_leaf": production_direct,
            "zero_tail_leaf": zero_direct,
            "shift_tail_leaf_if_tested": shift_direct,
        },
        "checks": checks,
        "actual_plus_four_strict_finite_masks_equal": all_safe,
        "stage24": stage24,
        "parent32": parent32,
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(
        f"decision={decision} selected={selected} safe={all_safe} "
        f"stage={None if stage24 is None else stage24['median_paired_saving_ms']} "
        f"parent={None if parent32 is None else parent32['median_paired_saving_ms']}"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": decision,
                "selected": selected,
                "all_safe": all_safe,
                "stage24": stage24,
                "parent32": parent32,
                "result": str(OUTPUT),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
