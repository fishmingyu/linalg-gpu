"""E1010a: n320 panel/CTA sweep at the real mixed512 pooled batch331.

Only the packed Householder reduction changes.  Production solve, compact-WY
replay, merge, and outer Newton remain unchanged.  Research-only; source
locked to E1009 and default CUDA queue.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"
OUTPUT = ROOT / "results/e1010a_n320_panel_cta_c7ba2c2c.json"
CONFIGS = ((2, 640), (2, 768), (3, 768))
ROTATIONS = (17, 5907, 99173, 20260703, 42, 314159265)
ORIGINAL_LEAF = sub.owned_eigh_n320
ORIGINAL_EIGH = torch.linalg.eigh
N = 320
TRI = N * (N + 1) // 2


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def watchdog(stage):
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift at {stage}: {observed} from {sub.__file__}")


def shared_bytes(panel):
    return (TRI + 2 * panel * N + N + 32 + 2 * panel) * 4


@lru_cache(maxsize=None)
def candidate_kernel(panel, threads):
    if (panel, threads) not in CONFIGS:
        raise ValueError((panel, threads))
    warps = threads // 32
    rows = threads // 16
    name = f"e1010a_reduce320_b{panel}_t{threads}"
    source = sub._e147_reduce320_source()
    anchors = {
        "shape": "constexpr int N=320,TRI=N*(N+1)/2,B=4;",
        "launch": "__launch_bounds__(1024,1)",
        "name": sub._E147_REDUCE320_NAME,
        "total0": "float total=tid<32?scratch[tid]:0.f;",
        "total1": "total=tid<32?scratch[tid]:0.f;",
        "update": "constexpr int PAIRS=16,ROWS=64;",
        "group": "constexpr int G=2;",
    }
    expected_counts = {"total1": 2}
    for label, anchor in anchors.items():
        if source.count(anchor) != expected_counts.get(label, 1):
            raise RuntimeError(f"anchor changed: {label}")
    source = source.replace(
        anchors["shape"],
        f"constexpr int N=320,TRI=N*(N+1)/2,B={panel};",
        1,
    )
    source = source.replace(
        anchors["launch"], f"__launch_bounds__({threads},1)", 1
    )
    source = source.replace(anchors["name"], name, 1)
    source = source.replace(
        anchors["total0"],
        f"float total=tid<{warps}?scratch[tid]:0.f;",
        1,
    )
    source = source.replace(
        anchors["total1"],
        f"total=tid<{warps}?scratch[tid]:0.f;",
        1,
    )
    source = source.replace(
        anchors["update"],
        f"constexpr int PAIRS=16,ROWS={rows};",
        1,
    )
    # G=2 is deliberately unchanged.  t640 gives exactly 320 owned rows;
    # t768 overcovers them while providing 48 trailing-update rows.
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, name), name
    )


@torch.no_grad()
def reduce_only(matrix, config):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, N), device=matrix.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    if config is None:
        kernel = sub._e147_reduce320_kernel()
        threads = 1024
        shared = sub._E147_REDUCE320_SHARED_BYTES
    else:
        panel, threads = config
        kernel = candidate_kernel(panel, threads)
        shared = shared_bytes(panel)
    kernel.launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=shared,
    )
    return saved, diagonal, off, timers


@torch.no_grad()
def candidate_leaf(matrix, config):
    batch = matrix.shape[0]
    saved, diagonal, off, timers = reduce_only(matrix, config)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(config):
    if config is not None:
        sub.owned_eigh_n320 = lambda matrix: candidate_leaf(matrix, config)
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    ), declared


@torch.no_grad()
def capture(actual):
    captured = {}
    original_dense = sub.mixed_dense_fast

    def dense_wrapper(matrix, *, hybrid_solver=None):
        captured["unified"] = matrix.detach().clone()
        return original_dense(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = dense_wrapper
    try:
        output = sub.custom_kernel(actual)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = original_dense

    def leaf_wrapper(matrix):
        captured["projected"] = matrix.detach().clone()
        return ORIGINAL_LEAF(matrix)

    sub.owned_eigh_n320 = leaf_wrapper
    try:
        output = sub.mixed_dense_fast(captured["unified"])
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    return captured


@torch.no_grad()
def dense_stage(unified, config):
    with patched(config):
        return sub.mixed_dense_fast(unified)


@torch.no_grad()
def parent(data, config, audit=False):
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(config):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired(functions, pairs):
    for function in functions.values():
        output = function()
        del output
    samples = {name: [] for name in functions}
    savings = {name: [] for name in functions if name != "production"}
    names = tuple(functions)
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        for name in savings:
            savings[name].append(local["production"] - local[name])
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_median_ms": {
            name: statistics.median(values) for name, values in savings.items()
        },
        "wins": {
            name: sum(value > 0 for value in values)
            for name, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def checked(matrix, output):
    checker = list(check_implementation(matrix, output))
    return {
        "checker": checker,
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


@torch.no_grad()
def main():
    watchdog("start")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default CUDA stream required")
    for config in CONFIGS:
        candidate_kernel(*config)
    watchdog("after_compile")
    actual, _ = matrix_for()
    captured = capture(actual)
    unified = captured["unified"]
    projected = captured["projected"]
    if tuple(unified.shape) != (331, 512, 512):
        raise RuntimeError(f"unexpected unified shape: {unified.shape}")
    if tuple(projected.shape) != (331, 320, 320):
        raise RuntimeError(f"unexpected projected shape: {projected.shape}")

    functions = {
        "production": lambda: reduce_only(projected, None),
        **{
            f"b{panel}_t{threads}": (
                lambda config=(panel, threads): reduce_only(projected, config)
            )
            for panel, threads in CONFIGS
        },
    }
    reducer_timing = paired(functions, 20)
    stage_checks = {}
    stage_functions = {"production": lambda: dense_stage(unified, None)}
    for config in CONFIGS:
        name = f"b{config[0]}_t{config[1]}"
        leaf_output = candidate_leaf(projected, config)
        leaf_check = checked(projected, leaf_output)
        del leaf_output
        stage_output = dense_stage(unified, config)
        stage_checks[name] = {
            "leaf": leaf_check,
            "dense_stage": checked(unified, stage_output),
        }
        del stage_output
        stage_functions[name] = (
            lambda config=config: dense_stage(unified, config)
        )
    stage_timing = paired(stage_functions, 24)
    watchdog("after_stage")

    eligible = [
        name for name, row in stage_checks.items()
        if row["leaf"]["checker"][0]
        and row["dense_stage"]["checker"][0]
        and stage_timing["paired_saving_median_ms"][name] >= 0.2
        and stage_timing["wins"][name] >= 18
    ]
    selected = max(
        eligible,
        key=lambda name: stage_timing["paired_saving_median_ms"][name],
        default=None,
    )
    actual_audit = None
    parent_timing = None
    rotations = []
    decision = "NO_GO_STAGE"
    if selected is not None:
        panel, threads = map(int, selected[1:].split("_t"))
        config = (panel, threads)
        production_output, production_exact = parent(actual, None, True)
        candidate_output, candidate_exact = parent(actual, config, True)
        actual_audit = {
            "production": {
                **checked(actual, production_output),
                "n512_exact": production_exact,
            },
            "candidate": {
                **checked(actual, candidate_output),
                "n512_exact": candidate_exact,
            },
        }
        del production_output, candidate_output
        actual_safe = bool(
            actual_audit["candidate"]["checker"][0]
            and actual_audit["candidate"]["finite"]
            and candidate_exact["rows"] <= production_exact["rows"]
        )
        if actual_safe:
            parent_timing = paired(
                {
                    "production": lambda: parent(actual, None)[0],
                    "candidate": lambda: parent(actual, config)[0],
                },
                24,
            )
            parent_safe = bool(
                parent_timing["paired_saving_median_ms"]["candidate"] >= 0.3
                and parent_timing["wins"]["candidate"] >= 18
            )
        else:
            parent_safe = False
        decision = "NO_GO_PARENT"
        if parent_safe:
            for rotation in ROTATIONS:
                local, declared = matrix_for(rotation)
                prod, prod_exact = parent(local, None, True)
                cand, cand_exact = parent(local, config, True)
                production_row = {
                    **checked(local, prod), "n512_exact": prod_exact
                }
                candidate_row = {
                    **checked(local, cand), "n512_exact": cand_exact
                }
                passed = bool(
                    candidate_row["checker"][0]
                    and candidate_row["finite"]
                    and cand_exact["rows"] <= prod_exact["rows"]
                )
                rotations.append({
                    "rotation": rotation,
                    "declared_seed": declared,
                    "production": production_row,
                    "candidate": candidate_row,
                    "passed": passed,
                })
                del local, prod, cand
                if not passed:
                    break
            decision = (
                "PROMOTE" if len(rotations) == len(ROTATIONS)
                and all(row["passed"] for row in rotations)
                else "NO_GO_ROTATIONS"
            )

    result = {
        "experiment": "E1010a n320 panel/CTA sweep",
        "submission_sha256": EXPECTED,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "captured_shapes": {
            "mixed_dense_psd_pooled": list(unified.shape),
            "projected_n320": list(projected.shape),
        },
        "production": {"panel": 4, "threads": 1024, "group": 2},
        "candidates": [
            {
                "panel": panel, "threads": threads, "group": 2,
                "pairs": 16, "rows": threads // 16,
                "shared_bytes": shared_bytes(panel),
            }
            for panel, threads in CONFIGS
        ],
        "unchanged": [
            "n320 cluster2 tridiagonal solve",
            "compact-WY reflector replay",
            "outer merge and full n512 Newton",
        ],
        "reducer_timing": reducer_timing,
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "selected": selected,
        "actual_audit": actual_audit,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "reducer": {
            "median_ms": reducer_timing["median_ms"],
            "saving_ms": reducer_timing["paired_saving_median_ms"],
            "wins": reducer_timing["wins"],
        },
        "stage_checks": stage_checks,
        "stage": {
            "median_ms": stage_timing["median_ms"],
            "saving_ms": stage_timing["paired_saving_median_ms"],
            "wins": stage_timing["wins"],
        },
        "selected": selected,
        "actual_audit": actual_audit,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
