"""E783: fixed-shape CQR96/192 RHS wave ownership for nearrank1024."""

from __future__ import annotations

from contextlib import contextmanager
import functools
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


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
EXPECTED_GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e783_nearrank_trsm_wave.json"
LOG = ROOT / "results/e783_nearrank_trsm_wave.log"
TILES192 = (32, 48, 64, 96, 128, 192)
TILES96 = (32, 48, 64, 96, 192)
ORIGINAL_SOLVE192 = sub._rankdef_right_solve192
ORIGINAL_SOLVE96 = sub._rankdef_right_solve96
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh
LOG_LINES: list[str] = []


def emit(message):
    print(message, flush=True)
    LOG_LINES.append(message)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {actual}")


def environment(stage):
    watchdog(stage)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU3: {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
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
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix_for(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@functools.cache
def trsm_kernel(rank: int, rows_tile: int):
    if rank not in (96, 192):
        raise ValueError(rank)
    name = f"e783_rankdef_trsm{rank}_rows{rows_tile}"
    source = sub._N160_FULL_CHOLESKY_SOURCE
    source = source.replace("constexpr int N = 160;", f"constexpr int N = {rank};")
    if rank == 96:
        source = source.replace(
            "constexpr int PANEL = 16;", "constexpr int PANEL = 32;"
        )
    source = source.replace("constexpr int ROWS = 32;", f"constexpr int ROWS = {rows_tile};")
    source = source.replace("constexpr int PITCH = 33;", f"constexpr int PITCH = {rows_tile + 1};")
    source = source.replace("right_trsm160_block16_rows32", name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve_tiled(matrix, lower, *, rank: int, rows_tile: int):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    trsm_kernel(rank, rows_tile).launch(
        (matrix.shape[0], (rows + rows_tile - 1) // rows_tile, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=rank * (rows_tile + 1) * 4,
    )
    return output


def solve192(matrix, lower):
    return solve_tiled(matrix, lower, rank=192, rows_tile=BEST_TILES[192])


def solve96(matrix, lower):
    return solve_tiled(matrix, lower, rank=96, rows_tile=BEST_TILES[96])


BEST_TILES = {192: 32, 96: 32}


@contextmanager
def patched(candidate: bool):
    if candidate:
        sub._rankdef_right_solve192 = solve192
        sub._rankdef_right_solve96 = solve96
    try:
        yield
    finally:
        sub._rankdef_right_solve192 = ORIGINAL_SOLVE192
        sub._rankdef_right_solve96 = ORIGINAL_SOLVE96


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


def timing(function, repeats=16):
    function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def capture_assets(data):
    assets = {192: [], 96: []}

    def wrap(rank, original):
        def local(matrix, lower):
            assets[rank].append((matrix.detach().clone(), lower.detach().clone()))
            return original(matrix, lower)
        return local

    sub._rankdef_right_solve192 = wrap(192, ORIGINAL_SOLVE192)
    sub._rankdef_right_solve96 = wrap(96, ORIGINAL_SOLVE96)
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._rankdef_right_solve192 = ORIGINAL_SOLVE192
        sub._rankdef_right_solve96 = ORIGINAL_SOLVE96
    return assets


@torch.no_grad()
def stage_sweep(assets):
    result = {}
    for rank, tiles in ((192, TILES192), (96, TILES96)):
        calls = assets[rank]
        baseline_outputs = [
            (ORIGINAL_SOLVE192 if rank == 192 else ORIGINAL_SOLVE96)(matrix, lower)
            for matrix, lower in calls
        ]
        rows = {}
        for tile in tiles:
            candidate_outputs = [
                solve_tiled(matrix, lower, rank=rank, rows_tile=tile)
                for matrix, lower in calls
            ]
            equivalence = {
                "bitwise_all": all(
                    torch.equal(base, candidate)
                    for base, candidate in zip(baseline_outputs, candidate_outputs)
                ),
                "max_abs": max(
                    float((base - candidate).abs().amax())
                    for base, candidate in zip(baseline_outputs, candidate_outputs)
                ),
            }

            def run_tile():
                return [
                    solve_tiled(matrix, lower, rank=rank, rows_tile=tile)
                    for matrix, lower in calls
                ]

            row = {
                "tile": tile,
                "shared_bytes": rank * (tile + 1) * 4,
                "call_shapes": [list(matrix.shape) for matrix, _ in calls],
                "equivalence": equivalence,
                "timing": timing(run_tile),
            }
            rows[str(tile)] = row
            emit(
                f"stage rank={rank} tile={tile} bitwise={equivalence['bitwise_all']} "
                f"median={row['timing']['median_ms']:.6f}ms"
            )
        safe = [
            row for row in rows.values() if row["equivalence"]["bitwise_all"]
        ]
        best = min(safe, key=lambda row: row["timing"]["median_ms"])
        result[str(rank)] = {"tiles": rows, "best_tile": best["tile"]}
        BEST_TILES[rank] = best["tile"]
    return result


def row_keys(matrix):
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(x) for x in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def audit(data, candidate):
    keys = row_keys(data)
    positions = {key: index for index, key in enumerate(keys)}
    certificate = []
    outside = []
    state = {"inside": False, "calls": 0}

    def cert(*args, **kwargs):
        state["calls"] += 1
        old = state["inside"]
        state["inside"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["inside"] = old

    def eigh(local, *args, **kwargs):
        if local.ndim == 3 and tuple(local.shape[-2:]) == (1024, 1024):
            (certificate if state["inside"] else outside).extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    sub._certify_eigh_output = cert
    torch.linalg.eigh = eigh
    try:
        with patched(candidate):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE
    checked = check_implementation(data, output)
    return {
        "checker": list(checked),
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "certificate_calls": state["calls"],
        "certificate_repair_indices": sorted({positions[key] for key in certificate}),
        "outside_exact_indices": sorted({positions[key] for key in outside}),
    }


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def paired(data, pairs=20):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "production"
            local[name] = elapsed(lambda candidate=candidate: parent(data, candidate))
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        emit(
            f"parent pair={index + 1:02d}/{pairs} prod={local['production']:.6f} "
            f"cand={local['candidate']:.6f} save={saving:+.6f}"
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    env_start = environment("start")
    actual = matrix_for()
    assets = capture_assets(actual)
    if len(assets[192]) != 6 or len(assets[96]) != 6:
        raise RuntimeError(
            f"unexpected CQR call counts: 192={len(assets[192])} 96={len(assets[96])}"
        )
    sweep = stage_sweep(assets)
    baseline_stage = sum(
        sweep[str(rank)]["tiles"]["32"]["timing"]["median_ms"]
        for rank in (192, 96)
    )
    candidate_stage = sum(
        sweep[str(rank)]["tiles"][str(BEST_TILES[rank])]["timing"]["median_ms"]
        for rank in (192, 96)
    )
    stage_saving = baseline_stage - candidate_stage
    checks = []
    masks_safe = True
    for rotation in (None, 5907):
        data = actual if rotation is None else matrix_for(rotation)
        production = audit(data, False)
        candidate = audit(data, True)
        masks_equal = all(
            production[key] == candidate[key]
            for key in (
                "certificate_calls",
                "certificate_repair_indices",
                "outside_exact_indices",
            )
        )
        safe = bool(
            production["checker"][0]
            and candidate["checker"][0]
            and production["finite"]
            and candidate["finite"]
            and masks_equal
        )
        checks.append(
            {
                "rotation": rotation,
                "production": production,
                "candidate": candidate,
                "masks_equal": masks_equal,
                "safe": safe,
            }
        )
        masks_safe &= safe
        emit(
            f"check rotation={rotation} safe={safe} masks={masks_equal} "
            f"repair={candidate['certificate_repair_indices']}"
        )
    parent20 = paired(actual) if masks_safe and stage_saving >= 0.3 else None
    gate = bool(
        masks_safe
        and parent20 is not None
        and parent20["median_paired_saving_ms"] >= 0.5
        and parent20["wins"] >= 15
    )
    result = {
        "experiment": "E783 nearrank CQR96/192 TRSM wave ownership",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "environment_finish": environment("finish"),
        "profile_source": "results/e783_nearrank_profile.json",
        "closed_branches_avoided": [
            "E716 final-low-CQR removal already integrated",
            "BW482 cluster4 fused CQR192 loses 5.318 ms",
            "E756 root range reduction fails base screen",
            "E717 final normalize removal fails correctness",
            "E759 null polar ablation changes repair mask",
            "ordinary GEMM replacement excluded",
        ],
        "stage_sweep": sweep,
        "best_tiles": BEST_TILES,
        "baseline_stage_ms": baseline_stage,
        "candidate_stage_ms": candidate_stage,
        "stage_saving_ms": stage_saving,
        "checks": checks,
        "parent20": parent20,
        "gate": {
            "required_parent_saving_ms": 0.5,
            "required_wins": 15,
            "passed": gate,
        },
        "decision": (
            "GO" if gate else "NO_GO_STAGE" if parent20 is None else "NO_GO_PARENT"
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    emit(
        f"decision={result['decision']} best={BEST_TILES} "
        f"stage_save={stage_saving:.6f} "
        f"parent_save={None if parent20 is None else parent20['median_paired_saving_ms']}"
    )
    LOG.write_text("\n".join(LOG_LINES) + "\n")


if __name__ == "__main__":
    main()
