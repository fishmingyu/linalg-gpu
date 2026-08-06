"""E858: screen cluster5/6/7 ownership for the mixed512 B32 chase.

The production cluster8 launch needs three cluster waves for the public
batch51 native-band subgroup on a 152-SM GB200.  Cluster6 fits 26 clusters
per wave and therefore covers 51 matrices in two waves.  This source-locked
experiment preserves the scalar association and safe-final dual-subgroup
schedule used by E727; only cluster ownership changes.
"""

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
OUTPUT = ROOT / "results/e858_mixed512_cluster_geometry_d7692a21.json"
CLUSTERS = (5, 6, 7)
STAGE_PAIRS = 16
PARENT_PAIRS = 16
STAGE_GATE_MS = 0.75
PARENT_GATE_MS = 0.50
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_name(cluster: int) -> str:
    return f"e858_band32_n512_cluster{cluster}_dual_safe_final"


def candidate_source(cluster: int) -> str:
    name = candidate_name(cluster)
    source = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", f"__cluster_dims__({cluster}, 1, 1)")
        .replace(
            "const int batch = blockIdx.x >> 1;",
            f"const int batch = blockIdx.x / {cluster};",
        )
        .replace("block += 2", f"block += {cluster}")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )
    source = (
        source.replace(
            "__shared__ float left_projection[storage_band];",
            "__shared__ float left_projection[2][storage_band];",
        )
        .replace(
            "__shared__ float right_projection[storage_band];",
            "__shared__ float right_projection[2][storage_band];",
        )
        .replace("__shared__ float scalar;", "__shared__ float scalar[2];")
    )
    header = (
        f"        for (int block = rank; block < block_count; block += {cluster}) {{"
    )
    if source.count(header) != 1:
        raise RuntimeError(f"cluster{cluster}: ownership anchor changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    # Pair only when the second owned block is also non-final.  Both warp
    # subgroups then take exactly the same CTA-wide barrier path.
    pair_limit = cluster + 1
    segment = segment.replace(
        header,
        f"        for (int block_wave = rank; block_wave < block_count; "
        f"block_wave += (block_wave + {pair_limit} < block_count ? "
        f"{2 * cluster} : {cluster})) {{\n"
        f"            const bool paired = block_wave + {pair_limit} < block_count;\n"
        "            const int subgroup = paired ? (warp >> 3) : 0;\n"
        "            const int local_warp = paired ? (warp & 7) : warp;\n"
        "            const int local_warps = paired ? 8 : warps;\n"
        f"            const int block = block_wave + subgroup * {cluster};",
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
    return source[:start] + segment + source[end:]


def ownership_audit(cluster: int) -> dict:
    rows = {}
    for block_count in range(1, 17):
        owners = []
        for rank in range(cluster):
            block_wave = rank
            while block_wave < block_count:
                paired = block_wave + cluster + 1 < block_count
                blocks = [block_wave]
                if paired:
                    blocks.append(block_wave + cluster)
                if paired and any(block + 1 >= block_count for block in blocks):
                    raise RuntimeError(
                        f"cluster{cluster} divergent final branch: "
                        f"count={block_count}, blocks={blocks}"
                    )
                owners.extend(blocks)
                block_wave += 2 * cluster if paired else cluster
        if sorted(owners) != list(range(block_count)):
            raise RuntimeError(
                f"cluster{cluster} ownership mismatch: "
                f"count={block_count}, owners={owners}"
            )
        rows[str(block_count)] = owners
    return {"all_block_counts_owned_once": True, "owners": rows}


@functools.cache
def candidate_kernel(cluster: int):
    name = candidate_name(cluster)
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(cluster), name), name
    )


@torch.no_grad()
def candidate(matrix: torch.Tensor, cluster: int):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel(cluster).launch(
        (matrix.shape[0] * cluster, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(cluster: int | None):
    if cluster is None:
        replacement = ORIGINAL
    else:
        replacement = lambda matrix: candidate(matrix, cluster)
    sub._e214_band32_to_tridiagonal_n512 = replacement
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, cluster: int | None):
    with patched(cluster):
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


def paired(production, trial, pairs: int) -> dict:
    production()
    trial()
    trial()
    production()
    torch.cuda.synchronize()
    base_samples, candidate_samples, savings = [], [], []
    for index in range(pairs):
        order = (("base", production), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        base_samples.append(row["base"])
        candidate_samples.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "base_median_ms": statistics.median(base_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
    }


def active_reflector_mask() -> torch.Tensor:
    mask = torch.zeros((512, 16, 64), device="cuda", dtype=torch.bool)
    for column in range(510):
        remaining = 512 - column - 2
        block_count = (remaining + 62) // 63
        mask[column, :block_count, :] = True
    return mask


@torch.no_grad()
def main() -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    if torch.cuda.current_stream().cuda_stream != torch.cuda.default_stream().cuda_stream:
        raise RuntimeError("default stream required")

    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    masks = sub.mixed_profile_masks(data)
    band = data[masks["band"]].contiguous()
    mask = active_reflector_mask()
    production_output = ORIGINAL(band)
    torch.cuda.synchronize()

    result = {
        "experiment": "E858 mixed512 cluster geometry",
        "source_hash": observed,
        "band_count": int(band.shape[0]),
        "sm_count": torch.cuda.get_device_properties(0).multi_processor_count,
        "stage_gate_ms": STAGE_GATE_MS,
        "parent_gate_ms": PARENT_GATE_MS,
        "variants": {},
    }
    winner = None
    winner_saving = -1.0e30
    for cluster in CLUSTERS:
        audit = ownership_audit(cluster)
        candidate_output = candidate(band, cluster)
        torch.cuda.synchronize()
        active_equal = bool(
            torch.equal(
                candidate_output[1][:, mask], production_output[1][:, mask]
            )
        )
        matrix_equal = bool(torch.equal(candidate_output[0], production_output[0]))
        finite = bool(
            torch.isfinite(candidate_output[0]).all()
            and torch.isfinite(candidate_output[1][:, mask]).all()
        )
        stage = paired(
            lambda: ORIGINAL(band),
            lambda c=cluster: candidate(band, c),
            STAGE_PAIRS,
        )
        variant = {
            "cluster": cluster,
            "clusters_per_wave": result["sm_count"] // cluster,
            "minimum_waves": (
                int(band.shape[0]) + result["sm_count"] // cluster - 1
            ) // (result["sm_count"] // cluster),
            "audit": audit,
            "matrix_bitwise": matrix_equal,
            "active_reflectors_bitwise": active_equal,
            "finite": finite,
            "stage": stage,
        }
        result["variants"][str(cluster)] = variant
        print(json.dumps(variant, indent=2), flush=True)
        if (
            matrix_equal
            and active_equal
            and finite
            and stage["paired_saving_median_ms"] > winner_saving
        ):
            winner = cluster
            winner_saving = stage["paired_saving_median_ms"]
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")

    if winner is None or winner_saving < STAGE_GATE_MS:
        result["decision"] = "NO_GO_STAGE_GATE"
    else:
        result["winner"] = winner
        baseline = parent(data, None)
        trial = parent(data, winner)
        result["parent_checks"] = {
            "baseline": list(check_implementation(data, baseline)),
            "candidate": list(check_implementation(data, trial)),
            "finite": bool(
                torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all()
            ),
        }
        if not result["parent_checks"]["candidate"][0]:
            result["decision"] = "NO_GO_PARENT_CORRECTNESS"
        else:
            result["parent"] = paired(
                lambda: parent(data, None),
                lambda: parent(data, winner),
                PARENT_PAIRS,
            )
            result["decision"] = (
                "GO"
                if result["parent"]["paired_saving_median_ms"] >= PARENT_GATE_MS
                and result["parent"]["wins"] >= 12
                else "NO_GO_PARENT_GATE"
            )
    if source_hash() != observed:
        raise RuntimeError("submission.py changed during experiment")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
