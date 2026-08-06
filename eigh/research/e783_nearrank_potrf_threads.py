"""E783 bounded POTRF96/192 thread-ownership screen."""

from __future__ import annotations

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
from research import e783_nearrank_trsm_wave as wave


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
OUTPUT = ROOT / "results/e783_nearrank_potrf_threads.json"
LOG = ROOT / "results/e783_nearrank_potrf_threads.log"
THREADS = {192: (128, 256, 512, 768, 1024), 96: (64, 128, 256, 512, 768)}


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel(rank: int, threads: int):
    name = f"e783_potrf{rank}_t{threads}"
    source = sub._N160_PACKED_FULL_CHOLESKY_SOURCE
    source = source.replace("constexpr int N = 160;", f"constexpr int N = {rank};")
    source = source.replace(
        "potrf160_packed_shared_full_output", name
    ).replace(
        "right_trsm160_packed_block16_rows32", f"e783_unused_trsm{rank}_t{threads}"
    )
    source = source.replace(
        "__launch_bounds__(256, 1)", f"__launch_bounds__({threads}, 1)", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def call(gram, rank: int, threads: int):
    output = torch.empty_like(gram)
    kernel(rank, threads).launch(
        (gram.shape[0], 1, 1),
        (threads, 1, 1),
        (gram, output, gram.shape[0], 1.0e-6),
        shared_mem=(rank * (rank + 1) // 2 + 1) * 4,
    )
    return output


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(function, repeats=16):
    function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    data = wave.matrix_for()
    assets = wave.capture_assets(data)
    result = {
        "experiment": "E783 nearrank CQR96/192 POTRF threads",
        "submission_sha256": EXPECTED_HASH,
        "default_stream": True,
        "ranks": {},
        "submission_modified": False,
    }
    lines = []
    total_baseline = 0.0
    total_candidate = 0.0
    for rank in (192, 96):
        grams = []
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        for matrix, _ in assets[rank]:
            grams.append(matrix.mT @ matrix)
        torch.set_float32_matmul_precision(previous)
        baseline_threads = 256 if rank == 192 else 128
        baseline_outputs = [call(gram, rank, baseline_threads) for gram in grams]
        rows = {}
        for threads in THREADS[rank]:
            outputs = [call(gram, rank, threads) for gram in grams]
            bitwise = all(
                torch.equal(base, candidate)
                for base, candidate in zip(baseline_outputs, outputs)
            )
            max_abs = max(
                float((base - candidate).abs().amax())
                for base, candidate in zip(baseline_outputs, outputs)
            )

            def run():
                return [call(gram, rank, threads) for gram in grams]

            record = {
                "threads": threads,
                "bitwise": bitwise,
                "max_abs": max_abs,
                "timing": timing(run),
            }
            rows[str(threads)] = record
            line = (
                f"rank={rank} threads={threads} bitwise={bitwise} "
                f"median={record['timing']['median_ms']:.6f}ms"
            )
            print(line, flush=True)
            lines.append(line)
        safe = [record for record in rows.values() if record["bitwise"]]
        best = min(safe, key=lambda record: record["timing"]["median_ms"])
        baseline_ms = rows[str(baseline_threads)]["timing"]["median_ms"]
        result["ranks"][str(rank)] = {
            "calls": len(grams),
            "rows": rows,
            "baseline_threads": baseline_threads,
            "best_threads": best["threads"],
            "saving_ms": baseline_ms - best["timing"]["median_ms"],
        }
        total_baseline += baseline_ms
        total_candidate += best["timing"]["median_ms"]
    saving = total_baseline - total_candidate
    result["baseline_stage_ms"] = total_baseline
    result["candidate_stage_ms"] = total_candidate
    result["stage_saving_ms"] = saving
    result["parent_run"] = False
    result["parent_not_run_reason"] = (
        "POTRF thread ownership plus the prior TRSM wave saving cannot reach "
        "the 0.5 ms parent gate"
    )
    result["decision"] = "NO_GO_STAGE_AMDAHL" if saving < 0.3 else "ADVANCE_PARENT"
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(f"decision={result['decision']} stage_saving={saving:.6f}")
    LOG.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
