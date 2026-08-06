"""E859: cluster5 with three concurrent owned blocks for mixed512 B32."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
OUTPUT = ROOT / "results/e859_mixed512_cluster5_triple_d7692a21.json"
NAME = "e859_band32_n512_cluster5_triple_safe_final"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512
PAIRS = 20
STAGE_GATE_MS = 0.75
PARENT_GATE_MS = 0.50


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source_code() -> str:
    code = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(5, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 5;")
        .replace("block += 2", "block += 5")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    code = (
        code.replace(
            "__shared__ float left_projection[storage_band];",
            "__shared__ float left_projection[3][storage_band];",
        )
        .replace(
            "__shared__ float right_projection[storage_band];",
            "__shared__ float right_projection[3][storage_band];",
        )
        .replace("__shared__ float scalar;", "__shared__ float scalar[3];")
    )
    header = "        for (int block = rank; block < block_count; block += 5) {"
    if code.count(header) != 1:
        raise RuntimeError("ownership anchor changed")
    begin = code.index(header)
    end = code.rindex("        cluster.sync();")
    segment = code[begin:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count;) {\n"
        "            // Count only non-final owned blocks.  Grouping a final\n"
        "            // block with a non-final block would diverge around the\n"
        "            // CTA-wide barriers in the cross-tile path.\n"
        "            const int nonfinal_groups = block_wave < block_count - 1\n"
        "                ? (block_count - 2 - block_wave) / 5 + 1 : 0;\n"
        "            const int groups = nonfinal_groups >= 3 ? 3\n"
        "                : (nonfinal_groups >= 2 ? 2 : 1);\n"
        "            const int subgroup = groups == 3\n"
        "                ? (warp >= 11 ? 2 : (warp >= 6 ? 1 : 0))\n"
        "                : (groups == 2 ? (warp >> 3) : 0);\n"
        "            const int first_warp = groups == 3\n"
        "                ? (subgroup == 0 ? 0 : (subgroup == 1 ? 6 : 11))\n"
        "                : (groups == 2 ? subgroup * 8 : 0);\n"
        "            const int local_warps = groups == 3\n"
        "                ? (subgroup == 0 ? 6 : 5)\n"
        "                : (groups == 2 ? 8 : warps);\n"
        "            const int local_warp = warp - first_warp;\n"
        "            const int block = block_wave + subgroup * 5;",
    )
    segment = (
        segment.replace(
            "for (int row = warp; row < length; row += warps)",
            "for (int row = local_warp; row < length; row += local_warps)",
        )
        .replace(
            "for (int row = warp; row < next_length; row += warps)",
            "for (int row = local_warp; row < next_length; row += local_warps)",
        )
        .replace("if (warp == 0)", "if (local_warp == 0)")
        .replace("right_projection[", "right_projection[subgroup][")
        .replace("left_projection[", "left_projection[subgroup][")
        .replace(
            "if (lane == 0) scalar = projection;",
            "if (lane == 0) scalar[subgroup] = projection;",
        )
        .replace(
            "const float diagonal_scalar = scalar;",
            "const float diagonal_scalar = scalar[subgroup];",
        )
        .replace(
            "if (lane == 0) scalar = cross;",
            "if (lane == 0) scalar[subgroup] = cross;",
        )
        .replace(
            "const float cross_scalar = scalar;",
            "const float cross_scalar = scalar[subgroup];",
        )
    )
    close = segment.rfind("        }")
    if close < 0:
        raise RuntimeError("ownership loop close changed")
    segment = (
        segment[:close]
        + "            block_wave += groups * 5;\n"
        + segment[close:]
    )
    return code[:begin] + segment + code[end:]


def ownership_audit() -> None:
    for block_count in range(1, 17):
        owners = []
        for rank in range(5):
            wave = rank
            while wave < block_count:
                nonfinal = (
                    (block_count - 2 - wave) // 5 + 1
                    if wave < block_count - 1
                    else 0
                )
                groups = 3 if nonfinal >= 3 else (2 if nonfinal >= 2 else 1)
                blocks = [wave + group * 5 for group in range(groups)]
                if groups > 1 and any(block + 1 >= block_count for block in blocks):
                    raise RuntimeError(
                        f"divergent final branch count={block_count} blocks={blocks}"
                    )
                owners.extend(blocks)
                wave += groups * 5
        if sorted(owners) != list(range(block_count)):
            raise RuntimeError(
                f"ownership mismatch count={block_count} owners={owners}"
            )


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source_code(), NAME), NAME)


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 5, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(enabled: bool):
    sub._e214_band32_to_tridiagonal_n512 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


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


def paired(base, trial, pairs: int) -> dict:
    base(); trial(); trial(); base(); torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"])
        cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


def active_mask() -> torch.Tensor:
    mask = torch.zeros((512, 16, 64), device="cuda", dtype=torch.bool)
    for column in range(510):
        remaining = 512 - column - 2
        mask[column, : (remaining + 62) // 63, :] = True
    return mask


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default stream required")
    ownership_audit()
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    baseline = ORIGINAL(band)
    trial = candidate(band)
    torch.cuda.synchronize()
    mask = active_mask()
    result = {
        "experiment": "E859 mixed512 cluster5 triple",
        "source_hash": observed,
        "band_count": int(band.shape[0]),
        "matrix_bitwise": bool(torch.equal(baseline[0], trial[0])),
        "active_reflectors_bitwise": bool(
            torch.equal(baseline[1][:, mask], trial[1][:, mask])
        ),
        "finite": bool(
            torch.isfinite(trial[0]).all() and torch.isfinite(trial[1][:, mask]).all()
        ),
    }
    if not all(
        result[key]
        for key in ("matrix_bitwise", "active_reflectors_bitwise", "finite")
    ):
        result["decision"] = "NO_GO_BITWISE"
    else:
        result["stage"] = paired(lambda: ORIGINAL(band), lambda: candidate(band), PAIRS)
        if result["stage"]["paired_saving_median_ms"] < STAGE_GATE_MS:
            result["decision"] = "NO_GO_STAGE_GATE"
        else:
            base_parent = parent(data, False)
            candidate_parent = parent(data, True)
            result["parent_checks"] = {
                "base": list(check_implementation(data, base_parent)),
                "candidate": list(check_implementation(data, candidate_parent)),
            }
            if not result["parent_checks"]["candidate"][0]:
                result["decision"] = "NO_GO_PARENT_CORRECTNESS"
            else:
                result["parent"] = paired(
                    lambda: parent(data, False),
                    lambda: parent(data, True),
                    PAIRS,
                )
                result["decision"] = (
                    "GO"
                    if result["parent"]["paired_saving_median_ms"] >= PARENT_GATE_MS
                    and result["parent"]["wins"] >= 15
                    else "NO_GO_PARENT_GATE"
                )
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
