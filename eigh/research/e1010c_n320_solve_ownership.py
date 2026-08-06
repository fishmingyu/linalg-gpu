"""E1010c pooled331 n320 phase profile and solve ownership sweep.

The reducer is unchanged (E997 already exhausted its matvec ownership).  This
profiles reduction, cluster2 solve, and compact-WY replay on the real mixed512
pooled operand, then tests 384/320-thread solve CTAs with the same 23 Sturm
steps and two-color MGS.  Research only; default queue; no Stream/Event APIs.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"
OUTPUT = ROOT / "results/e1010c_n320_solve_ownership_c7ba2c2c.json"
DECLARED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub.owned_eigh_n320


def module_hash() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def workspace_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def capture_leaf(parent: torch.Tensor) -> torch.Tensor:
    captured = {}

    def wrapped(matrix: torch.Tensor):
        captured["leaf"] = matrix.detach().clone()
        return ORIGINAL_LEAF(matrix)

    sub.owned_eigh_n320 = wrapped
    try:
        output = sub.custom_kernel(parent)
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    if "leaf" not in captured:
        raise RuntimeError("mixed512 did not call pooled n320 leaf")
    if captured["leaf"].shape != (331, 320, 320):
        raise RuntimeError(f"unexpected pooled shape {captured['leaf'].shape}")
    return captured["leaf"]


def allocate(matrix: torch.Tensor) -> dict[str, torch.Tensor]:
    batch = matrix.shape[0]
    return {
        "vectors": torch.empty_like(matrix),
        "values": torch.empty((batch, 320), device=matrix.device),
        "saved": torch.empty_like(matrix),
        "diagonal": torch.empty((batch, 320), device=matrix.device),
        "off_diagonal": torch.empty((batch, 320), device=matrix.device),
        "timers": torch.empty((batch, 5), device=matrix.device, dtype=torch.int64),
    }


def reduce_launch(matrix: torch.Tensor, assets: dict[str, torch.Tensor]):
    sub._e147_reduce320_kernel().launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (
            matrix,
            assets["saved"],
            assets["diagonal"],
            assets["off_diagonal"],
            assets["timers"],
        ),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )


@functools.cache
def solve_kernel(threads: int):
    if threads == 512:
        return sub._e147_solve320_kernel()
    warps = threads // 32
    name = f"e1010c_n320_solve23_cluster2_t{threads}"
    source = sub._e147_solve320_source().replace(
        sub._E147_SOLVE320_NAME, name
    )
    if source.count("__launch_bounds__(512, 1)") != 1:
        raise RuntimeError("solve launch-bounds template changed")
    source = source.replace(
        "__launch_bounds__(512, 1)",
        f"__launch_bounds__({threads}, 1)",
        1,
    )
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("parallel MGS stride template changed")
    source = source.replace(
        "local_eigen += 16", f"local_eigen += {2 * warps}", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve_launch(assets: dict[str, torch.Tensor], threads: int):
    batch = assets["values"].shape[0]
    solve_kernel(threads).launch(
        (batch * 2, 1, 1),
        (threads, 1, 1),
        (
            assets["saved"],
            assets["diagonal"],
            assets["off_diagonal"],
            assets["vectors"],
            assets["values"],
            assets["timers"],
        ),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )


def replay(assets: dict[str, torch.Tensor]):
    return sub._tensor_wy_backtransform_saved_(
        assets["vectors"], assets["saved"]
    )


def elapsed(function, prepare=None) -> float:
    if prepare is not None:
        prepare()
        torch.cuda.synchronize()
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def timing(function, *, prepare=None, repeats=15) -> dict:
    for _ in range(3):
        if prepare is not None:
            prepare()
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [elapsed(function, prepare) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
        "repeats": repeats,
    }


def paired_solve(
    production: dict[str, torch.Tensor],
    candidate: dict[str, torch.Tensor],
    threads: int,
    pairs=20,
) -> dict:
    functions = {
        "production": lambda: solve_launch(production, 512),
        "candidate": lambda: solve_launch(candidate, threads),
    }
    for label in ("production", "candidate", "candidate", "production"):
        functions[label]()
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = ("production", "candidate")
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            row[label] = elapsed(functions[label])
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def candidate_leaf(matrix: torch.Tensor, threads: int):
    assets = allocate(matrix)
    reduce_launch(matrix, assets)
    solve_launch(assets, threads)
    return replay(assets), assets["values"]


@contextlib.contextmanager
def patched(threads: int | None):
    if threads is None:
        yield
        return
    sub.owned_eigh_n320 = lambda matrix: candidate_leaf(matrix, threads)
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


@torch.no_grad()
def parent(matrix: torch.Tensor, threads: int | None):
    with patched(threads):
        return sub.custom_kernel(matrix)


def paired_parent(matrix: torch.Tensor, threads: int, pairs=20) -> dict:
    functions = {
        "production": lambda: parent(matrix, None),
        "candidate": lambda: parent(matrix, threads),
    }
    for label in ("production", "candidate", "candidate", "production"):
        output = functions[label]()
        del output
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = ("production", "candidate")
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            row[label] = elapsed(functions[label])
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def main() -> None:
    if module_hash() != EXPECTED:
        raise RuntimeError(f"frozen source drift: {module_hash()}")
    workspace_history = [{"phase": "start", "sha256": workspace_hash()}]
    actual = matrix_for()
    leaf = capture_leaf(actual)
    production = allocate(leaf)
    reduce_launch(leaf, production)
    solve_launch(production, 512)
    torch.cuda.synchronize()
    raw_vectors = production["vectors"].clone()
    raw_values = production["values"].clone()

    phases = {
        "reduction": timing(lambda: reduce_launch(leaf, production)),
        "cluster2_solve": timing(lambda: solve_launch(production, 512)),
        "backtransform": timing(
            lambda: replay(production),
            prepare=lambda: production["vectors"].copy_(raw_vectors),
        ),
        "complete_leaf": timing(lambda: ORIGINAL_LEAF(leaf)),
    }
    workspace_history.append(
        {"phase": "after_profile", "sha256": workspace_hash()}
    )
    variants = []
    selected = None
    if phases["cluster2_solve"]["median_ms"] >= 1.0:
        for threads in (384, 320):
            candidate = allocate(leaf)
            candidate["saved"].copy_(production["saved"])
            candidate["diagonal"].copy_(production["diagonal"])
            candidate["off_diagonal"].copy_(production["off_diagonal"])
            candidate["timers"].copy_(production["timers"])
            solve_launch(candidate, threads)
            torch.cuda.synchronize()
            row = {
                "threads": threads,
                "warps": threads // 32,
                "parity_stride": 2 * (threads // 32),
                "timing": paired_solve(
                    production, candidate, threads
                ),
                "value_max_abs_diff": float(
                    (candidate["values"] - raw_values).abs().max()
                ),
                "vector_max_abs_diff": float(
                    (candidate["vectors"] - raw_vectors).abs().max()
                ),
                "finite": bool(
                    torch.isfinite(candidate["values"]).all().item()
                    and torch.isfinite(candidate["vectors"]).all().item()
                ),
            }
            variants.append(row)
            print(json.dumps(row), flush=True)
        selected = max(
            (row for row in variants if row["finite"]),
            key=lambda row: row["timing"]["paired_saving_median_ms"],
            default=None,
        )
    workspace_history.append(
        {"phase": "after_sweep", "sha256": workspace_hash()}
    )

    actual_check = None
    parent_timing = None
    rotations = []
    decision = "NO_GO_SOLVE_BELOW_1MS"
    if phases["cluster2_solve"]["median_ms"] >= 1.0:
        decision = "NO_GO_STAGE"
        if (
            selected is not None
            and selected["timing"]["paired_saving_median_ms"] >= 0.15
        ):
            threads = selected["threads"]
            candidate_output = parent(actual, threads)
            actual_check = list(
                check_implementation(actual, candidate_output)
            )
            del candidate_output
            if actual_check[0]:
                parent_timing = paired_parent(actual, threads)
                if parent_timing["paired_saving_median_ms"] >= 0.3:
                    decision = "ROTATION_GATE"
                    for rotation in ROTATIONS:
                        local = matrix_for(rotation)
                        output = parent(local, threads)
                        check = list(check_implementation(local, output))
                        rotations.append(
                            {"rotation": rotation, "checker": check}
                        )
                        del local, output
                        if not check[0]:
                            decision = "NO_GO_ROTATION"
                            break
                    else:
                        decision = "PROMOTE_RESEARCH"
                else:
                    decision = "NO_GO_PARENT"
            else:
                decision = "NO_GO_ACTUAL"
    workspace_history.append(
        {"phase": "finish", "sha256": workspace_hash()}
    )
    result = {
        "experiment": "E1010c pooled331 n320 solve ownership",
        "frozen_source_sha256": EXPECTED,
        "module_source": str(Path(sub.__file__)),
        "leaf_shape": list(leaf.shape),
        "phase_profile": phases,
        "variants": variants,
        "selected": selected,
        "stage_gate_ms": 0.15,
        "parent_gate_ms": 0.3,
        "actual_checker": actual_check,
        "parent": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "workspace_submission_history": workspace_history,
        "frozen_source_sha256_at_finish": module_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
