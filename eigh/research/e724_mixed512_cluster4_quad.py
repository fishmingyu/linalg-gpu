"""Cluster4/four-subgroup ownership for mixed512's B32 chase."""

from __future__ import annotations

import contextlib, functools, hashlib, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
NAME = "e724_band32_n512_cluster4_dual"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x >> 2;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[2][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[2][storage_band];",
    ).replace(
        "__shared__ float scalar;", "__shared__ float scalar[2];",
    )
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("owned-block anchor changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 4 < block_count ? 8 : 4)) {\n"
        "            const bool paired = block_wave + 4 < block_count;\n"
        "            const int subgroup = paired ? (warp >> 3) : 0;\n"
        "            const int local_warp = paired ? (warp & 7) : warp;\n"
        "            const int local_warps = paired ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 4;",
    )
    segment = segment.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += local_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = local_warp; row < next_length; row += local_warps)",
    ).replace(
        "if (warp == 0)", "if (local_warp == 0)"
    ).replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace(
        "left_projection[", "left_projection[subgroup]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[subgroup] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[subgroup];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[subgroup] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[subgroup];",
    )
    return source[:start] + segment + source[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device, dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched(use_candidate):
    sub._e214_band32_to_tridiagonal_n512 = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def common_band(data):
    masks = sub.mixed_profile_masks(data)
    band = data[masks["band"]].contiguous()
    return band


@torch.no_grad()
def parent(data, use_candidate):
    with patched(use_candidate):
        return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache(); begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1: order = tuple(reversed(order))
        row = {}
        for label, fn in order: row[label] = elapsed(fn)
        a.append(row[False]); b.append(row[True]); savings.append(row[False]-row[True])
    return {
        "production_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
        "production_samples": a, "candidate_samples": b, "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    data = matrix_for(); band = common_band(data)
    production = ORIGINAL(band); trial = candidate(band)
    numerical = {
        "band_count": band.shape[0],
        "matrix_max_abs": float((trial[0]-production[0]).abs().amax()),
        "reflector_max_abs": float((trial[1]-production[1]).abs().amax()),
        "finite": bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: candidate(band), 24)
    result = {"experiment": "E724 mixed512 cluster4 dual", "source_hash": source_hash(),
              "numerical": numerical, "stage24": stage}
    print("numerical", numerical, "stage", stage, flush=True)
    if stage["saving_median_ms"] >= 0.25 and stage["wins"] >= 18:
        checks=[]; strict=True
        for rotation in ROTATIONS:
            local = data if rotation is None else matrix_for(rotation)
            output=parent(local,True); check=check_implementation(local,output)
            row={"rotation":rotation,"check":check};checks.append(row);print(row,flush=True)
            strict &= bool(check[0])
            if not strict: break
        result["checks"]=checks
        if strict: result["parent24"]=paired(lambda:parent(data,False),lambda:parent(data,True),24)
    print(json.dumps(result,indent=2),flush=True)
    (ROOT/"results/e724_mixed512_cluster4_quad.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__": main()
