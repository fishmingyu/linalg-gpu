"""B200 retile sweep for E549's upper-triangle symmetric update.

Research only.  The QR/T/product/control/companion path is unchanged; each
variant changes only the final upper-tile size and Triton launch meta, while
retaining the same two rank-32 products and mirrored transpose store.
``submission.py`` is never edited.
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
import triton


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
RESULT_PATH = ROOT / "results/b200_e549_symmetric_update_retile.json"
ORIGINAL_UPDATE = sub._e549_symmetric_compact_block_update

# The production control is included explicitly.  Block128 is intentionally
# conservative because its 128x128 accumulator can exceed a legal register
# footprint; compile/launch failures are recorded rather than hidden.
CONFIGS = (
    (32, 4, 1),
    (32, 4, 2),
    (32, 8, 1),
    (32, 8, 2),
    (32, 8, 3),
    (64, 4, 1),
    (64, 4, 2),
    (64, 8, 1),
    (64, 8, 2),
    (64, 8, 3),
    (128, 4, 1),
    (128, 8, 1),
    (128, 8, 2),
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment():
    assert_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("retile sweep requires the default CUDA stream")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == EXPECTED_GPU_UUID
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"GPU2 is not exclusive: {foreign}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def config_name(config):
    block, warps, stages = config
    return f"b{block}_w{warps}_s{stages}"


def matrix_for(global_seed=None):
    declared = DECLARED_SEED
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def dense_exact(data):
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    return exact[~native].contiguous(), {
        "exact": int(exact.shape[0]),
        "dense_exact": int((~native).sum().item()),
        "native_band": int(native.sum().item()),
    }


@torch.no_grad()
def candidate_update(
    matrix,
    panel,
    triangular,
    *,
    active_start,
    precision,
    config,
):
    block, warps, stages = config
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    upstream_tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, 32), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, upstream_tiles)](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=3,
    )
    control = torch.empty((batch, 32, 32), device=matrix.device)
    sub._compact_control_once_kernel[(batch,)](
        product,
        panel,
        triangular,
        control,
        n,
        active_start,
        panel_rows,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    companion = torch.empty_like(product)
    sub._compact_companion_apply_kernel[(batch, upstream_tiles)](
        product,
        panel,
        triangular,
        control,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        num_warps=8,
        num_stages=2,
    )
    output = torch.empty_like(matrix)
    tiles = triton.cdiv(n, block)
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    pair_rows, pair_columns = sub._e549_upper_tile_pairs(device_index, tiles)
    sub._e549_symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix,
        panel,
        companion,
        output,
        pair_rows,
        pair_columns,
        n,
        active_start,
        panel_rows,
        block=block,
        use_tf32x3=precision == "tf32x3",
        num_warps=warps,
        num_stages=stages,
    )
    return output


@contextmanager
def patched(config=None):
    if config is not None:
        def update(matrix, panel, triangular, *, active_start, precision):
            return candidate_update(
                matrix,
                panel,
                triangular,
                active_start=active_start,
                precision=precision,
                config=config,
            )

        sub._e549_symmetric_compact_block_update = update
    try:
        yield
    finally:
        sub._e549_symmetric_compact_block_update = ORIGINAL_UPDATE


@torch.no_grad()
def stage(data, config=None):
    with patched(config):
        return sub.dense_to_band32(
            data,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
        )


@torch.no_grad()
def parent(data, config=None):
    with patched(config):
        return sub.custom_kernel(data)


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


def paired(functions, pairs, label):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"prod={row['production']:.6f} cand={row['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "samples_ms": samples,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def stage_difference(dense, config):
    production = stage(dense, None)
    candidate = stage(dense, config)
    torch.cuda.synchronize()
    result = {
        "band_bitwise": bool(torch.equal(production[0], candidate[0])),
        "band_max_abs": float((production[0] - candidate[0]).abs().amax().item()),
        "candidate_asymmetry_max_abs": float(
            (candidate[0] - candidate[0].mT).abs().amax().item()
        ),
        "panel_count_equal": len(production[1]) == len(candidate[1]),
        "panel_max_abs": max(
            float((left[1] - right[1]).abs().amax().item())
            for left, right in zip(production[1], candidate[1])
        ),
        "triangular_max_abs": max(
            float((left[2] - right[2]).abs().amax().item())
            for left, right in zip(production[1], candidate[1])
        ),
    }
    del production, candidate
    return result


@torch.no_grad()
def checked_parent(data, config):
    output = parent(data, config)
    checker = check_implementation(data, output)
    return checker


@torch.no_grad()
def main():
    env = environment()
    actual = matrix_for()
    dense, counts = dense_exact(actual)
    if counts["dense_exact"] != 20:
        raise RuntimeError(f"expected dense-exact20, got {counts}")
    result = {
        "experiment": "B200 E549 symmetric upper update retile sweep",
        "submission_sha256": EXPECTED_HASH,
        "submission_modified": False,
        "environment": env,
        "actual_counts": counts,
        "production_config": {"block": 64, "num_warps": 8, "num_stages": 2},
        "screen": {},
        "best": None,
        "formal_stage24": None,
        "actual_checker": None,
        "rotations": [],
        "parent32": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")

    for config in CONFIGS:
        name = config_name(config)
        try:
            difference = stage_difference(dense, config)
            timing = paired(
                {
                    "production": lambda: stage(dense, None),
                    "candidate": lambda config=config: stage(dense, config),
                },
                6,
                f"screen_{name}",
            )
            result["screen"][name] = {
                "config": {
                    "block": config[0],
                    "num_warps": config[1],
                    "num_stages": config[2],
                },
                "difference": difference,
                "timing": timing,
                "error": None,
            }
        except Exception as error:
            result["screen"][name] = {
                "config": {
                    "block": config[0],
                    "num_warps": config[1],
                    "num_stages": config[2],
                },
                "difference": None,
                "timing": None,
                "error": repr(error),
            }
            print(f"screen_{name} failed={error!r}", flush=True)
        assert_hash(f"screen_{name}")
        RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")

    viable = [
        row
        for row in result["screen"].values()
        if row["error"] is None
        and row["difference"]["band_bitwise"]
    ]
    if not viable:
        result["decision"] = "NO_GO_NO_VIABLE_RETILE"
    else:
        best = max(
            viable,
            key=lambda row: row["timing"]["median_paired_saving_ms"],
        )
        config = (
            best["config"]["block"],
            best["config"]["num_warps"],
            best["config"]["num_stages"],
        )
        result["best"] = best["config"] | {
            "screen_median_paired_saving_ms": best["timing"][
                "median_paired_saving_ms"
            ],
            "screen_wins": best["timing"]["wins"],
        }
        result["formal_stage24"] = paired(
            {
                "production": lambda: stage(dense, None),
                "candidate": lambda: stage(dense, config),
            },
            24,
            "formal_stage",
        )
        # The retile stays numerically eligible if actual and all four global
        # rotations pass.  Only then spend the parent32 budget.
        result["actual_checker"] = checked_parent(actual, config)
        if result["actual_checker"][0]:
            for seed in ROTATIONS:
                rotated = matrix_for(seed)
                checker = checked_parent(rotated, config)
                result["rotations"].append(
                    {"global_seed": seed, "checker": checker}
                )
                print(f"rotation={seed} checker={checker}", flush=True)
                del rotated
                assert_hash(f"rotation_{seed}")
                RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
        rotations_ok = bool(
            len(result["rotations"]) == len(ROTATIONS)
            and all(row["checker"][0] for row in result["rotations"])
        )
        if rotations_ok:
            result["parent32"] = paired(
                {
                    "production": lambda: parent(actual, None),
                    "candidate": lambda: parent(actual, config),
                },
                32,
                "parent",
            )
        parent_go = bool(
            result["parent32"] is not None
            and result["parent32"]["median_paired_saving_ms"] >= 0.2
        )
        result["decision"] = (
            "GO_RETILE"
            if rotations_ok and parent_go
            else "NO_GO_PARENT_OR_CORRECTNESS_GATE"
        )

    assert_hash("finish")
    result["submission_sha256_at_finish"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "best": result["best"],
                "formal_stage24": result["formal_stage24"],
                "actual_checker": result["actual_checker"],
                "parent32": result["parent32"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
