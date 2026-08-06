"""E1003a: sweep LAPACK sparse-fallback row-tile parallelism.

The integrated E1001a build kernel is unchanged.  This research wrapper varies
only the second fallback-apply launch's ``row_tiles`` value over
4/8/16/32/64/128.  Every candidate is checked bitwise against the integrated
row_tiles=64 route on the captured actual rank-96 stage before timing.

Research-only, source locked, default CUDA queue, no custom streams/events.
"""

from __future__ import annotations

from contextlib import contextmanager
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
EXPECTED = "25439fdc63592f62d7bcbf06c36d94282f81434419180fd9a66c8d171250edb9"
OUTPUT = ROOT / "results/e1003a_lapack_sparse_row_tiles_25439fdc.json"
DECLARED = 780001
ROW_TILES = (4, 8, 16, 32, 64, 128)
ROTATIONS = (17, 5907)
ORIGINAL = sub._lapack_rr96_rotate_order
CAPTURED = None
LAST_FLAGS = None


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def candidate(
    base_q: torch.Tensor,
    projected: torch.Tensor,
    repaired: torch.Tensor,
    indices: torch.Tensor,
    local_values: torch.Tensor,
    row_tiles: int,
):
    global LAST_FLAGS
    batch, n, _ = base_q.shape
    if (
        n != 512
        or projected.shape != base_q.shape
        or repaired.shape != (batch, 512, 96)
        or indices.shape != (batch, 96)
        or local_values.shape != (batch, 96)
        or row_tiles not in ROW_TILES
    ):
        raise ValueError("E1003a requires fixed n512 rank96 layouts")
    output_values = torch.empty((batch, 512), device=base_q.device)
    order = torch.empty(
        (batch, 512), device=base_q.device, dtype=torch.int32
    )
    slots = torch.empty_like(order)
    flags = torch.empty(
        (batch,), device=base_q.device, dtype=torch.int32
    )
    sub._lapack_rr96_rotate_order_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            output_values,
            order,
            slots,
            flags,
            batch,
        ),
    )
    sub._lapack_rr96_rotate_order_apply_kernel().launch(
        (batch * row_tiles, 1, 1),
        (256, 1, 1),
        (
            base_q,
            repaired,
            order,
            slots,
            flags,
            row_tiles,
            batch,
        ),
    )
    LAST_FLAGS = flags
    return base_q, output_values


@torch.no_grad()
def capture_then_original(*args):
    global CAPTURED
    CAPTURED = tuple(args)
    return ORIGINAL(*args)


def make_route(row_tiles: int):
    def route(base_q, projected, repaired, indices, local_values):
        return candidate(
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            row_tiles,
        )

    return route


@contextmanager
def patched(function):
    sub._lapack_rr96_rotate_order = function
    try:
        yield
    finally:
        sub._lapack_rr96_rotate_order = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, function):
    with patched(function):
        return sub.custom_kernel(data)


def equality(reference, trial) -> dict:
    return {
        "q_bitwise": bool(torch.equal(reference[0], trial[0])),
        "l_bitwise": bool(torch.equal(reference[1], trial[1])),
        "q_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "l_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "l_sorted": bool(
            (trial[1][:, :-1] <= trial[1][:, 1:]).all().item()
        ),
    }


def synchronized_ms(function, setup=None) -> float:
    if setup is not None:
        setup()
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired(
    functions: dict,
    setups: dict,
    pairs: int,
    label: str,
) -> dict:
    for name in ("production", "candidate", "candidate", "production"):
        setup = setups.get(name)
        if setup is not None:
            setup()
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = synchronized_ms(functions[name], setups.get(name))
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def stage_equivalence(captured, row_tiles: int) -> dict:
    reference_base = captured[0].clone()
    reference = candidate(reference_base, *captured[1:], 64)
    torch.cuda.synchronize()
    reference_flags = LAST_FLAGS.detach().clone()
    trial_base = captured[0].clone()
    trial = candidate(trial_base, *captured[1:], row_tiles)
    torch.cuda.synchronize()
    trial_flags = LAST_FLAGS.detach().clone()
    result = equality(reference, trial)
    result.update(
        {
            "reference_fallback_rows": int(reference_flags.sum().item()),
            "candidate_fallback_rows": int(trial_flags.sum().item()),
            "flags_bitwise": bool(torch.equal(reference_flags, trial_flags)),
        }
    )
    del reference, trial, reference_base, trial_base
    return result


def stage_timing(captured, row_tiles: int) -> dict:
    pristine = captured[0].clone()
    production_workspace = pristine.clone()
    candidate_workspace = pristine.clone()
    result = paired(
        {
            "production": lambda: candidate(
                production_workspace, *captured[1:], 64
            ),
            "candidate": lambda: candidate(
                candidate_workspace, *captured[1:], row_tiles
            ),
        },
        {
            "production": lambda: production_workspace.copy_(pristine),
            "candidate": lambda: candidate_workspace.copy_(pristine),
        },
        24,
        f"stage_tiles{row_tiles}",
    )
    del pristine, production_workspace, candidate_workspace
    return result


def write_result(result) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    sub._lapack_rr96_rotate_order_kernel()
    sub._lapack_rr96_rotate_order_apply_kernel()
    actual = matrix_for()
    global CAPTURED
    CAPTURED = None
    production_actual = parent(actual, capture_then_original)
    if CAPTURED is None:
        raise RuntimeError("actual rank96 stage was not captured")
    captured = CAPTURED
    result = {
        "experiment": "E1003a LAPACK sparse fallback row_tiles sweep",
        "source_sha256": observed,
        "default_queue_only": True,
        "row_tiles": list(ROW_TILES),
        "actual_production_checker": list(
            check_implementation(actual, production_actual)
        ),
        "sweep": {},
        "selected": None,
        "selected_actual": None,
        "parent_timing": None,
        "rotations": [],
        "decision": "RUNNING",
    }
    del production_actual

    safe = []
    for row_tiles in ROW_TILES:
        print("equivalence row_tiles", row_tiles, flush=True)
        equivalent = stage_equivalence(captured, row_tiles)
        print("timing row_tiles", row_tiles, flush=True)
        timing = stage_timing(captured, row_tiles)
        row = {"equivalence": equivalent, "stage_timing": timing}
        row["safe"] = bool(
            equivalent["q_bitwise"]
            and equivalent["l_bitwise"]
            and equivalent["l_sorted"]
            and equivalent["flags_bitwise"]
            and equivalent["reference_fallback_rows"] == 67
        )
        result["sweep"][str(row_tiles)] = row
        if row["safe"]:
            safe.append(row_tiles)
        print(row_tiles, row, flush=True)
        write_result(result)
        torch.cuda.empty_cache()

    if not safe:
        result["decision"] = "NO_GO_EQUIVALENCE"
        result["source_sha256_at_finish"] = digest()
        write_result(result)
        return

    selected = max(
        safe,
        key=lambda value: result["sweep"][str(value)]["stage_timing"][
            "paired_saving_median_ms"
        ],
    )
    result["selected"] = selected
    route = make_route(selected)
    candidate_actual = parent(actual, route)
    torch.cuda.synchronize()
    fallback_rows = int(LAST_FLAGS.sum().item())
    production_actual = parent(actual, ORIGINAL)
    actual_equal = equality(production_actual, candidate_actual)
    candidate_check = list(check_implementation(actual, candidate_actual))
    result["selected_actual"] = {
        "equivalence": actual_equal,
        "checker": candidate_check,
        "fallback_rows": fallback_rows,
    }
    del production_actual, candidate_actual, captured
    CAPTURED = None
    torch.cuda.empty_cache()

    result["parent_timing"] = paired(
        {
            "production": lambda: parent(actual, ORIGINAL),
            "candidate": lambda: parent(actual, route),
        },
        {"production": None, "candidate": None},
        24,
        f"parent_tiles{selected}",
    )

    rotations_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        production = parent(data, ORIGINAL)
        trial = parent(data, route)
        torch.cuda.synchronize()
        flags = int(LAST_FLAGS.sum().item())
        equivalent = equality(production, trial)
        checker = list(check_implementation(data, trial))
        row = {
            "rotation": rotation,
            "equivalence": equivalent,
            "checker": checker,
            "fallback_rows": flags,
            "passed": bool(
                equivalent["q_bitwise"]
                and equivalent["l_bitwise"]
                and equivalent["l_sorted"]
                and checker[0]
            ),
        }
        result["rotations"].append(row)
        rotations_safe &= row["passed"]
        print("rotation", row, flush=True)
        del data, production, trial

    timing = result["parent_timing"]
    result["decision"] = (
        "PROMOTE"
        if actual_equal["q_bitwise"]
        and actual_equal["l_bitwise"]
        and candidate_check[0]
        and rotations_safe
        and timing["paired_saving_median_ms"] >= 0.08
        and timing["wins"] >= 18
        else "NO_GO_PARENT"
    )
    result["source_sha256_at_finish"] = digest()
    write_result(result)
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
