"""E820: oracle dense20 + native-band11 economics for mixed1024 exact31.

The oracle uses generator labels only to establish the performance ceiling.
It never patches submission.py, creates no auxiliary CUDA stream, and runs
only on physical GPU3's default stream.  If this ceiling misses the 8.75-ms
gate, device-stat classification is intentionally not investigated.
"""

from __future__ import annotations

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

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
EXPECTED_VISIBLE = "3"
EXPECTED_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e820_exact31_oracle_pool.json"
LOG = ROOT / "results/e820_exact31_oracle_pool.log"
DECLARED_SEED = 770002
EFFECTIVE_SEED = benchmark_input_seed(DECLARED_SEED)
PAIRS = 16
PHASE_REPEATS = 10
GATE_MS = 8.75


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def check_hash(stage: str) -> str:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")
    return observed


def environment(stage: str) -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != EXPECTED_VISIBLE:
        raise RuntimeError(f"expected physical GPU3, CUDA_VISIBLE_DEVICES={visible!r}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_UUID:
        raise RuntimeError(f"wrong GPU UUID: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(
                {"pid": int(fields[0]), "used_memory_mib": fields[2]}
            )
    if foreign:
        raise RuntimeError(f"foreign processes on physical GPU3: {foreign}")
    return {
        "stage": stage,
        "cuda_visible_devices": visible,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
        "source_sha256": source_hash(),
    }


@torch.no_grad()
def route_masks(matrix: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(matrix)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered), stats


@torch.no_grad()
def scatter_grouped(
    dense_output,
    band_output,
    permutation: torch.Tensor,
    dense_count: int,
    output_vectors: torch.Tensor | None = None,
    output_values: torch.Tensor | None = None,
):
    dense_q, dense_l = dense_output
    band_q, band_l = band_output
    if output_vectors is None:
        output_vectors = torch.empty(
            (permutation.numel(), 1024, 1024),
            device=dense_q.device,
            dtype=torch.float32,
        )
    if output_values is None:
        output_values = torch.empty(
            (permutation.numel(), 1024),
            device=dense_q.device,
            dtype=torch.float32,
        )
    sub._bw431_scatter_ordinary[
        (permutation.numel(), triton.cdiv(1024 * 1024, 1024))
    ](
        dense_q,
        dense_l,
        band_q,
        band_l,
        permutation,
        output_vectors,
        output_values,
        dense_count=dense_count,
        N=1024,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return output_vectors, output_values


@torch.no_grad()
def oracle_call(matrix: torch.Tensor, permutation: torch.Tensor, dense_count: int):
    packed = matrix[permutation].contiguous()
    dense = packed[:dense_count]
    band = packed[dense_count:]
    dense_output = sub._dense_1024_specialized(
        dense, low_precision_sign=True
    )
    band_output = sub._e549_owned_exact1024(band)
    return scatter_grouped(dense_output, band_output, permutation, dense_count)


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


@torch.no_grad()
def paired(production, candidate) -> dict:
    production(); candidate(); candidate(); production()
    torch.cuda.synchronize()
    old, new, savings, orders = [], [], [], []
    for index in range(PAIRS):
        order = (("production", production), ("oracle", candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        old.append(row["production"])
        new.append(row["oracle"])
        savings.append(row["production"] - row["oracle"])
        orders.append(",".join(name for name, _ in order))
        print(
            f"pair={index + 1:02d}/{PAIRS} old={old[-1]:.6f} "
            f"oracle={new[-1]:.6f} saving={savings[-1]:.6f}",
            flush=True,
        )
    return {
        "pairs": PAIRS,
        "production_median_ms": statistics.median(old),
        "oracle_median_ms": statistics.median(new),
        "independent_median_saving_ms": statistics.median(old)
        - statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "oracle_wins": sum(value > 0 for value in savings),
        "production_samples_ms": old,
        "oracle_samples_ms": new,
        "paired_savings_ms": savings,
        "orders": orders,
    }


@torch.no_grad()
def phase_timing(
    matrix: torch.Tensor,
    permutation: torch.Tensor,
    dense_count: int,
) -> dict:
    names = ("pack", "dense20", "band11", "scatter")
    samples = {name: [] for name in names}
    totals = []
    for repeat in range(PHASE_REPEATS + 2):
        clear_l2_cache()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        events[0].record()
        packed = matrix[permutation].contiguous()
        events[1].record()
        dense_output = sub._dense_1024_specialized(
            packed[:dense_count], low_precision_sign=True
        )
        events[2].record()
        band_output = sub._e549_owned_exact1024(packed[dense_count:])
        events[3].record()
        output = scatter_grouped(
            dense_output, band_output, permutation, dense_count
        )
        events[4].record()
        events[-1].synchronize()
        if repeat >= 2:
            row = {
                name: float(events[index].elapsed_time(events[index + 1]))
                for index, name in enumerate(names)
            }
            for name, value in row.items():
                samples[name].append(value)
            totals.append(sum(row.values()))
            print(f"phase={repeat - 1:02d}/{PHASE_REPEATS} {row}", flush=True)
        del output, dense_output, band_output, packed
    return {
        "repeats": PHASE_REPEATS,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_sum_ms": statistics.median(totals),
        "samples_ms": samples,
        "sum_samples_ms": totals,
    }


@torch.no_grad()
def main() -> None:
    check_hash("start")
    environment_start = environment("start")
    matrix = generate_input(60, 1024, 2, EFFECTIVE_SEED, "mixed")
    labels = mixed_labels(60, 1024, EFFECTIVE_SEED)
    _, _, _, exact_mask, stats = route_masks(matrix)
    exact = matrix[exact_mask].contiguous()
    exact_labels = labels[exact_mask]
    exact_stats = stats[exact_mask].contiguous()

    profile_ids = {name: index for index, name in enumerate(ref._MIXED_PROFILES)}
    band_profile = profile_ids["band"]
    oracle_dense = exact_labels != band_profile
    group = (~oracle_dense).to(torch.int32)
    permutation = torch.argsort(group, stable=True)
    dense_count = int(oracle_dense.sum().item())
    band_count = int((~oracle_dense).sum().item())
    if (dense_count, band_count) != (20, 11):
        raise RuntimeError(f"unexpected oracle split: {dense_count}, {band_count}")

    counts = {
        name: int((exact_labels == index).sum().item())
        for index, name in enumerate(ref._MIXED_PROFILES)
        if bool((exact_labels == index).any().item())
    }
    packed = exact[permutation].contiguous()
    dense_input = packed[:dense_count]
    band_input = packed[dense_count:]

    dense_output = sub._dense_1024_specialized(
        dense_input, low_precision_sign=True
    )
    band_output = sub._e549_owned_exact1024(band_input)
    oracle_output = scatter_grouped(
        dense_output, band_output, permutation, dense_count
    )
    production_output = sub._e549_owned_exact1024(exact)
    torch.cuda.synchronize()
    correctness = {
        "dense20": list(check_implementation(dense_input, dense_output)),
        "band11": list(check_implementation(band_input, band_output)),
        "oracle_exact31": list(check_implementation(exact, oracle_output)),
        "production_exact31": list(
            check_implementation(exact, production_output)
        ),
        "oracle_all_finite": bool(
            all(torch.isfinite(value).all().item() for value in oracle_output)
        ),
    }
    del dense_output, band_output, oracle_output, production_output, packed

    production = lambda: sub._e549_owned_exact1024(exact)
    candidate = lambda: oracle_call(exact, permutation, dense_count)
    comparison = paired(production, candidate)
    phases = phase_timing(exact, permutation, dense_count)
    passed_checker = bool(correctness["oracle_exact31"][0])
    passed_gate = (
        passed_checker
        and comparison["paired_saving_median_ms"] >= GATE_MS
    )

    result = {
        "experiment": "E820 exact31 oracle pooled-subset economics",
        "snapshot": {
            "source_path": "submission.py",
            "source_sha256": EXPECTED_HASH,
            "archive_path": "archive/e813_candidate_504cd8ce/submission.py",
            "archive_sha256": hashlib.sha256(
                (ROOT / "archive/e813_candidate_504cd8ce/submission.py").read_bytes()
            ).hexdigest(),
        },
        "environment_start": environment_start,
        "input": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": EFFECTIVE_SEED,
            "exact_count": int(exact.shape[0]),
            "profile_counts": counts,
            "oracle_dense_profiles": [
                "spectrum",
                "psd",
                "rankdef",
                "nearrank",
                "rowscale",
            ],
            "dense_count": dense_count,
            "band_count": band_count,
            "oracle_uses_generator_labels": True,
            "exact_route_stats": exact_stats.cpu().tolist(),
        },
        "correctness": correctness,
        "paired_total_stage": comparison,
        "phase_timing": phases,
        "gate": {
            "required_paired_saving_ms": GATE_MS,
            "checker_pass": passed_checker,
            "paired_saving_ms": comparison["paired_saving_median_ms"],
            "passed": passed_gate,
        },
        "device_guard_followup": {
            "performed": False,
            "reason": (
                "oracle economics passed; static guard audit required next"
                if passed_gate
                else (
                    "oracle passed correctness but missed the 8.75-ms "
                    "economics gate"
                    if passed_checker
                    else "oracle failed correctness"
                )
            ),
        },
        "environment_finish": environment("finish"),
        "submission_sha256_at_finish": check_hash("finish"),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    summary = [
        f"snapshot={EXPECTED_HASH}",
        f"profiles={counts} dense={dense_count} band={band_count}",
        f"correctness={correctness}",
        f"paired={comparison}",
        f"phases={phases}",
        f"gate={result['gate']}",
    ]
    LOG.write_text("\n".join(summary) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
