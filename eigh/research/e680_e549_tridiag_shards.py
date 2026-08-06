"""Research-only E549 n1024 tridiagonal shard sweep on frozen production."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "302444aa2e6243741514532a2c94a133f7d14b993bd83f26621f9200cfda1b5b"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e680_e549_tridiag_shards.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
SHARDS = (4, 8, 16, 32)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL = sub._e549_tridiag_solve1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(result, stage):
    observed = source_hash()
    result.setdefault("hash_watchdog", []).append(
        {"stage": stage, "sha256": observed, "matches": observed == EXPECTED_HASH}
    )
    print(f"hash stage={stage} sha={observed} match={observed == EXPECTED_HASH}", flush=True)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment_audit():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "2":
        raise RuntimeError("expected CUDA_VISIBLE_DEVICES=2")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("non-default stream")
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
        fields = [item.strip() for item in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == str(props.uuid)
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_processes": foreign,
    }


def matrix_for(declared_seed):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared_seed), "mixed"
    )


@functools.cache
def sharded_kernel(shards: int):
    threads = 1024 // shards
    name = f"e680_tridiag1024_s42_split{shards}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)")
        .replace("for (int step = 0; step < 30; ++step)",
                 "for (int step = 0; step < 42; ++step)")
        .replace("tridiag_twisted512", name)
    )
    old = '''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    new = f'''    constexpr int SHARDS = {shards};
    constexpr int EIGEN_PER_SHARD = {threads};
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{'''
    if source.count(old) != 1:
        raise RuntimeError("tridiagonal source anchor changed")
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(source.replace(old, new, 1), name), name
    )


@torch.no_grad()
def launch(matrix, shards):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    threads = 1024 // shards
    sharded_kernel(shards).launch(
        (batch * shards, 1, 1),
        (threads, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@contextlib.contextmanager
def variant(shards):
    sub._e549_tridiag_solve1024 = (
        ORIGINAL if shards is None else lambda matrix: launch(matrix, shards)
    )
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, shards):
    with variant(shards):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_tridiagonal(matrix):
    captured = []

    def capture(value):
        captured.append(value.detach().clone())
        return ORIGINAL(value)

    sub._e549_tridiag_solve1024 = capture
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one E549 solve call, got {len(captured)}")
    return output, captured[0]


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


def paired(production, candidate, pairs, label, result):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in arms:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
        watchdog(result, f"{label}_{pair_index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def output_check(matrix, output):
    checked = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": [bool(checked[0]), checked[1]], "all_finite": finite}


@torch.no_grad()
def main():
    result = {
        "experiment": "E680 E549 tridiag1024 shard sweep",
        "expected_submission_sha256": EXPECTED_HASH,
        "shards": list(SHARDS),
        "steps": 42,
        "submission_modified": False,
        "auxiliary_streams": False,
    }
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit()
        actual = matrix_for(DECLARED_SEED)
        production_parent, tridiagonal = capture_tridiagonal(actual)
        reference_vectors, reference_values = ORIGINAL(tridiagonal)
        torch.cuda.synchronize()

        result["direct"] = {}
        eligible = []
        for shards in SHARDS:
            candidate_vectors, candidate_values = launch(tridiagonal, shards)
            torch.cuda.synchronize()
            direct = {
                "threads": 1024 // shards,
                "vectors_bitwise": bool(torch.equal(reference_vectors, candidate_vectors)),
                "values_bitwise": bool(torch.equal(reference_values, candidate_values)),
                "vectors_max_abs": float(
                    (reference_vectors - candidate_vectors).abs().amax().item()
                ),
                "values_max_abs": float(
                    (reference_values - candidate_values).abs().amax().item()
                ),
            }
            direct["bitwise"] = direct["vectors_bitwise"] and direct["values_bitwise"]
            result["direct"][str(shards)] = direct
            print(f"direct shards={shards} {direct}", flush=True)
            if direct["bitwise"]:
                eligible.append(shards)
            watchdog(result, f"direct_{shards}")
        if not eligible:
            raise RuntimeError("no bitwise shard candidate")

        result["stage24"] = {}
        for shards in eligible:
            result["stage24"][str(shards)] = paired(
                lambda: ORIGINAL(tridiagonal),
                lambda shards=shards: launch(tridiagonal, shards),
                STAGE_PAIRS,
                f"stage_split{shards}",
                result,
            )
        chosen = max(
            eligible,
            key=lambda shards: result["stage24"][str(shards)][
                "paired_saving_median_ms"
            ],
        )
        result["chosen_shards"] = chosen
        watchdog(result, "mid_after_stage")

        actual_candidate = parent(actual, chosen)
        result["actual_checks"] = {
            "production": output_check(actual, production_parent),
            "candidate": output_check(actual, actual_candidate),
        }
        result["rotations"] = []
        for rotation in ROTATIONS:
            declared = _combine(DECLARED_SEED, rotation)
            matrix = matrix_for(declared)
            output = parent(matrix, chosen)
            row = {
                "rotation": rotation,
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                **output_check(matrix, output),
            }
            result["rotations"].append(row)
            print(
                f"rotation={rotation} checker={row['checker'][0]} "
                f"finite={row['all_finite']}",
                flush=True,
            )
            del matrix, output
            watchdog(result, f"rotation_{rotation}")

        strict = bool(
            result["actual_checks"]["candidate"]["checker"][0]
            and result["actual_checks"]["candidate"]["all_finite"]
            and all(
                row["checker"][0] and row["all_finite"]
                for row in result["rotations"]
            )
        )
        result["parent32"] = paired(
            lambda: parent(actual, None),
            lambda: parent(actual, chosen),
            PARENT_PAIRS,
            f"parent_split{chosen}",
            result,
        )
        parent_stats = result["parent32"]
        result["gate"] = {
            "all_direct_bitwise": all(
                result["direct"][str(shards)]["bitwise"] for shards in SHARDS
            ),
            "actual_and_rotations_strict": strict,
            "parent_paired_saving_at_least_0_3ms": (
                parent_stats["paired_saving_median_ms"] >= 0.3
            ),
            "parent_wins_at_least_24": (
                parent_stats["candidate_faster_pairs"] >= 24
            ),
        }
        result["decision"] = (
            "PROMOTE"
            if all(result["gate"].values())
            else "NO_GO"
        )
        watchdog(result, "post")
        result["environment_after"] = environment_audit()
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
        result["submission_sha256_at_write"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({
            "decision": result["decision"],
            "chosen_shards": result.get("chosen_shards"),
            "direct": result.get("direct"),
            "stage24": {
                key: {
                    "paired_saving_median_ms": value["paired_saving_median_ms"],
                    "wins": value["candidate_faster_pairs"],
                }
                for key, value in result.get("stage24", {}).items()
            },
            "parent32": result.get("parent32"),
            "gate": result.get("gate"),
            "hash": result["submission_sha256_at_write"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
