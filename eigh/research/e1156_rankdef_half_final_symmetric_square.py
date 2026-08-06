"""E1156: triangular FP16-input/FP32-output final rankdef projector square."""

from contextlib import contextmanager
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1154_mixed512_lowrank_half_projector import (
    identity_minus_scaled_half,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "020bc833b2bf0cadf45f977e42b5f3ff1599420e6f88e20aa64d43abde0c1f83"
ORIGINAL = sub._rankdef_eigh_512_guarded
CONFIGS = {
    "b32w4s2": (32, 4, 2),
    "b64w4s2": (64, 4, 2),
    "b64w8s2": (64, 8, 2),
    "b64w8s3": (64, 8, 3),
}


@triton.jit
def half_symmetric_square_fp32_kernel(
    source,
    output,
    pair_rows,
    pair_columns,
    n: tl.constexpr,
    block: tl.constexpr,
    block_k: tl.constexpr,
):
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    tile_m = tl.load(pair_rows + pair)
    tile_n = tl.load(pair_columns + pair)
    rows = tile_m * block + tl.arange(0, block)
    columns = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block_k):
        inner = start + tl.arange(0, block_k)
        left = tl.load(
            source
            + batch * n * n
            + rows[:, None] * n
            + inner[None, :]
        )
        right = tl.load(
            source
            + batch * n * n
            + inner[:, None] * n
            + columns[None, :]
        )
        accumulator += tl.dot(left, right)
    if tile_m == tile_n:
        accumulator = 0.5 * (accumulator + tl.trans(accumulator))
    base = batch * n * n
    tl.store(
        output + base + rows[:, None] * n + columns[None, :],
        accumulator,
    )
    tl.store(
        output + base + columns[:, None] * n + rows[None, :],
        tl.trans(accumulator),
        mask=tile_m != tile_n,
    )


def half_symmetric_square_fp32(source, config):
    block, warps, stages = CONFIGS[config]
    n = source.shape[-1]
    tiles = triton.cdiv(n, block)
    pair_rows, pair_columns = sub._e549_upper_tile_pairs(
        source.device.index, tiles
    )
    output = torch.empty_like(source, dtype=torch.float32)
    half_symmetric_square_fp32_kernel[
        (source.shape[0], pair_rows.numel())
    ](
        source,
        output,
        pair_rows,
        pair_columns,
        n=n,
        block=block,
        block_k=block,
        num_warps=warps,
        num_stages=stages,
    )
    return output


def build_candidate(config):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_eigh_512_guarded ",
        f"def e1156_rankdef_{config} ",
        1,
    )
    old = (
        "        projector =_identity_minus_scaled (data ,upper )\n"
        "        for _ in range (5 ):\n"
        "            projector =projector @projector \n"
        "        projector =0.5 *(projector +projector .mT )\n"
    )
    new = (
        "        projector =identity_minus_scaled_half (data ,upper )\n"
        "        for _ in range (4 ):\n"
        "            projector =projector @projector \n"
        f"        projector =half_symmetric_square_fp32 (projector ,'{config}')\n"
    )
    if source.count(old) != 1:
        raise RuntimeError("rankdef projector block changed")
    namespace = dict(sub.__dict__)
    namespace.update(
        identity_minus_scaled_half=identity_minus_scaled_half,
        half_symmetric_square_fp32=half_symmetric_square_fp32,
    )
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e1156_rankdef_{config}"]


CANDIDATES = {config: build_candidate(config) for config in CONFIGS}


@contextmanager
def patched(config):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if config == "base" else CANDIDATES[config]
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def parent(data, config):
    with patched(config):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, config, repeats):
    functions = {
        False: lambda: parent(data, "base"),
        True: lambda: parent(data, config),
    }
    for enabled in (False, True, True, False):
        functions[enabled]()
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(functions[enabled])
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", choices=CONFIGS)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    base = parent(data, "base")
    candidate = parent(data, args.config)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1156 rankdef triangular final projector square",
        "config": args.config,
        "submission_sha256": digest,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
    }
    del base, candidate
    if result["candidate_checker"][0]:
        result["timing"] = paired(data, args.config, args.pairs)
    output = ROOT / f"results/e1156_rankdef_{args.config}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
