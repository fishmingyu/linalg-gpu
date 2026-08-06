"""Source-locked B2/B3/B4 panel sweep for dense512's n160 reducer."""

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
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007c_n160_block_panel_sweep_7417ba4a.json"
ORIGINAL = sub._e107_eigh160


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


def shared_bytes(panel):
    return (160 * 161 // 2 + 2 * panel * 160 + 160 + 32 + 2 * panel) * 4


@functools.cache
def reduce_kernel(panel: int, threads: int):
    warps = threads // 32
    group = 4 if threads >= 640 else 2
    rows = threads // 16
    name = f"e1007c_reduce160_b{panel}_t{threads}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=160,TRI=N*(N+1)/2,B={panel};",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace("__launch_bounds__(768,1)", f"__launch_bounds__({threads},1)")
        .replace(
            "total=tid<24?scratch[tid]:0.f",
            f"total=tid<{warps}?scratch[tid]:0.f",
        )
        .replace("constexpr int G=4;", f"constexpr int G={group};")
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS=16,ROWS={rows};",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(data, panel, threads):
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
def leaf(data, panel, threads):
    batch = data.shape[0]
    saved, diagonal, off_diagonal, timers = reduce(data, panel, threads)
    vectors = torch.empty_like(data)
    values = torch.empty_like(diagonal)
    sub._e107_solve160_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(config):
    if config is not None:
        panel, threads = config
        sub._e107_eigh160 = lambda data: leaf(data, panel, threads)
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL


def parent(data, config):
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


def paired(baseline, candidate, pairs=12):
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
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def capture(data):
    holder = {}

    def wrapper(leaves):
        holder["leaves"] = leaves.detach().clone()
        return ORIGINAL(leaves)

    sub._e107_eigh160 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
    finally:
        sub._e107_eigh160 = ORIGINAL
    return holder["leaves"]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    leaves = capture(data)
    configs = ((2, 384), (2, 512), (2, 640), (3, 512), (4, 512))
    result = {
        "experiment": "E1007c n160 blocked Householder panel sweep",
        "source_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "configs": {},
    }
    for config in configs:
        panel, threads = config
        name = f"b{panel}_t{threads}"
        stage = paired(
            lambda: sub._e102_reduce160_kernel().launch(
                (leaves.shape[0], 1, 1),
                (512, 1, 1),
                (
                    leaves,
                    torch.empty_like(leaves),
                    torch.empty(leaves.shape[:-1], device=leaves.device),
                    torch.empty(leaves.shape[:-1], device=leaves.device),
                    torch.empty((leaves.shape[0], 5), device=leaves.device, dtype=torch.int64),
                ),
                shared_mem=56 * 1024,
            ),
            lambda config=config: reduce(leaves, *config),
            10,
        )
        output = parent(data, config)
        checker = list(check_implementation(data, output))
        del output
        parent_timing = None
        if checker[0] and stage["paired_saving_median_ms"] >= 0.15:
            parent_timing = paired(
                lambda: parent(data, None),
                lambda config=config: parent(data, config),
                16,
            )
        result["configs"][name] = {
            "panel": panel,
            "threads": threads,
            "stage": stage,
            "checker": checker,
            "parent": parent_timing,
        }
        print(name, result["configs"][name], flush=True)

    survivors = [
        (name, row) for name, row in result["configs"].items()
        if row["parent"] is not None
        and row["parent"]["paired_saving_median_ms"] >= 0.25
        and row["parent"]["wins"] >= 12
    ]
    rotations = []
    winner = max(
        survivors,
        key=lambda item: item[1]["parent"]["paired_saving_median_ms"],
        default=(None, None),
    )[0]
    if winner is not None:
        row = result["configs"][winner]
        config = (row["panel"], row["threads"])
        for rotation in (17, 5907, 99173, 20260703):
            local = matrix_for(rotation)
            output = parent(local, config)
            checker = list(check_implementation(local, output))
            rotations.append({"rotation": rotation, "checker": checker})
            del local, output
            if not checker[0]:
                break
    result["winner"] = winner
    result["rotations"] = rotations
    result["decision"] = (
        "PROMOTE" if winner is not None and len(rotations) == 4
        and all(row["checker"][0] for row in rotations) else "NO_GO"
    )
    result["source_sha256_at_finish"] = digest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"winner": winner, "rotations": rotations, "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
