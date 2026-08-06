"""E1009d: panel/CTA sweep for rankdef512's pooled n96 reducer."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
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
EXPECTED = "c47c85b82e31ea63d444f06d70046504d70320dd0d09fa1137912f7f65f59706"
OUTPUT = ROOT / "results/e1009d_rankdef_n96_block_panel_c47c85b8.json"
ORIGINAL_LEAF = sub._e204_rankdef_n96_eigh
ORIGINAL_EIGH = torch.linalg.eigh


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


def shared_bytes(panel: int) -> int:
    return (96 * 97 // 2 + 2 * panel * 96 + 96 + 32 + 2 * panel) * 4


@functools.cache
def reduce_kernel(panel: int, threads: int):
    warps = threads // 32
    pairs = 8
    rows = threads // pairs
    name = f"e1009d_reduce96_b{panel}_t{threads}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=96,TRI=N*(N+1)/2,B={panel};",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace("__launch_bounds__(768,1)", f"__launch_bounds__({threads},1)")
        .replace(
            "total=tid<24?scratch[tid]:0.f",
            f"total=tid<{warps}?scratch[tid]:0.f",
        )
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS={pairs},ROWS={rows};",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(data: torch.Tensor, panel: int, threads: int):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reduce_kernel(panel, threads).launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=shared_bytes(panel),
    )
    return saved, diagonal, off_diagonal, timers


@torch.no_grad()
def leaf(data: torch.Tensor, panel: int, threads: int):
    batch = data.shape[0]
    saved, diagonal, off_diagonal, timers = reduce(data, panel, threads)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    sub._e204_rankdef_n96_solve_kernel().launch(
        (batch, 1, 1),
        (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._N96_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(config):
    if config is not None:
        panel, threads = config
        sub._e204_rankdef_n96_eigh = (
            lambda data: leaf(data, panel, threads)
        )
    try:
        yield
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_LEAF


@torch.no_grad()
def parent(data: torch.Tensor, config, audit: bool = False):
    exact = {"calls": 0, "rows": 0}

    def counted(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = counted
    try:
        with patched(config):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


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


def paired(baseline, candidate, pairs: int):
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    rows = []
    for index in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def capture(data: torch.Tensor):
    holder = {}

    def wrapper(leaves):
        holder["leaves"] = leaves.detach().clone()
        return ORIGINAL_LEAF(leaves)

    sub._e204_rankdef_n96_eigh = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
    finally:
        sub._e204_rankdef_n96_eigh = ORIGINAL_LEAF
    return holder["leaves"]


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    leaves = capture(data)
    configs = ((2, 192), (2, 256), (3, 256))
    result = {
        "experiment": "E1009d rankdef n96 blocked reducer",
        "source_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "configs": {},
    }
    for config in configs:
        panel, threads = config
        name = f"b{panel}_t{threads}"
        stage = paired(
            lambda: sub._e204_rankdef_n96_reduce_kernel().launch(
                (leaves.shape[0], 1, 1),
                (256, 1, 1),
                (
                    leaves,
                    torch.empty_like(leaves),
                    torch.empty(leaves.shape[:-1], device=leaves.device),
                    torch.empty(leaves.shape[:-1], device=leaves.device),
                    torch.empty(
                        (leaves.shape[0], 5),
                        device=leaves.device,
                        dtype=torch.int64,
                    ),
                ),
                shared_mem=sub._E204_RANKDEF_N96_REDUCE_SHARED,
            ),
            lambda config=config: reduce(leaves, *config),
            10,
        )
        output, exact = parent(data, config, audit=True)
        checker = list(check_implementation(data, output))
        del output
        parent_timing = None
        if (
            checker[0]
            and exact["rows"] == 0
            and stage["paired_saving_median_ms"] >= 0.12
        ):
            parent_timing = paired(
                lambda: parent(data, None),
                lambda config=config: parent(data, config),
                16,
            )
        result["configs"][name] = {
            "stage": stage,
            "checker": checker,
            "exact": exact,
            "parent": parent_timing,
        }
        print(name, result["configs"][name], flush=True)
    survivors = [
        (name, row) for name, row in result["configs"].items()
        if row["parent"] is not None
        and row["parent"]["paired_saving_median_ms"] >= 0.2
        and row["parent"]["wins"] >= 12
    ]
    winner = max(
        survivors,
        key=lambda item: item[1]["parent"]["paired_saving_median_ms"],
        default=(None, None),
    )[0]
    rotations = []
    if winner is not None:
        panel, threads = map(int, winner[1:].split("_t"))
        for rotation in (17, 5907, 99173, 20260703):
            local = matrix_for(rotation)
            output, exact = parent(local, (panel, threads), audit=True)
            checker = list(check_implementation(local, output))
            rotations.append(
                {"rotation": rotation, "checker": checker, "exact": exact}
            )
            del local, output
    result["winner"] = winner
    result["rotations"] = rotations
    result["decision"] = (
        "PROMOTE"
        if winner is not None and len(rotations) == 4
        and all(row["checker"][0] and row["exact"]["rows"] == 0 for row in rotations)
        else "NO_GO"
    )
    result["source_sha256_at_finish"] = digest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"winner": winner, "rotations": rotations, "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
