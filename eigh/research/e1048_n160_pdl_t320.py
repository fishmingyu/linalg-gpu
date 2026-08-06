"""E1048: combine the current n160 PDL pipeline with a 320-thread reducer.

The older non-PDL screen found that ten warps were faster than twelve for the
B2 reduction.  This current-source experiment changes only reducer ownership;
the solve, per-matrix ready protocol, PDL launch, and replay are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "03bf77b4099c3245b0ce5825d283994606abd717e7ede7c669943c93b243de04"
OUTPUT = ROOT / "results/e1048_n160_pdl_t320_03bf77b4.json"
NAME = "e1048_reduce160_block2_pdl_t320"
ORIGINAL = sub._e107_eigh160


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def reducer_source() -> str:
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=160,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(320,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<10?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=16,ROWS=20;")
    )
    entry = " int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    if source.count(entry) != 1:
        raise RuntimeError("reducer entry changed")
    source = source.replace(
        entry,
        entry + '\n if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);',
        1,
    )
    tail = """  timers[mid*5+1]=clock64();
 }
}"""
    ready = """  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}"""
    if source.count(tail) != 1:
        raise RuntimeError("reducer tail changed")
    return source.replace(tail, ready, 1)


REDUCER = sub.CUDAKernel(sub._fast_nvrtc_compile(reducer_source(), NAME), NAME)


@torch.no_grad()
def candidate(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    REDUCER.launch(
        (batch, 1, 1),
        (320, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E1008_REDUCE160_BLOCK2_SHARED,
    )
    sub._e107_solve160_kernel().launch_pdl(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled: bool):
    sub._e107_eigh160 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL


def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    value = fn()
    end.record()
    end.synchronize()
    del value
    return float(begin.elapsed_time(end))


def paired(old, new, repeats: int):
    for fn in (old, new, new, old):
        value = fn()
        del value
    rows = []
    for index in range(repeats):
        order = (("base", old), ("candidate", new))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "repeats": repeats,
        "rows": rows,
    }


def benchmark_parent(data: torch.Tensor):
    result = paired(lambda: parent(data, False), lambda: parent(data, True), 20)
    output = parent(data, True)
    result["checker"] = list(check_implementation(data, output))
    return result


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    torch.manual_seed(1048)
    raw = torch.randn((1280, 160, 160), device="cuda")
    leaves = 0.5 * (raw + raw.mT)
    q0, l0 = ORIGINAL(leaves)
    q1, l1 = candidate(leaves)
    dense = generate_input(640, 512, 2, benchmark_input_seed(1029), "dense")
    mixed = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    report = {
        "experiment": "E1048 n160 PDL + 320-thread reducer",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf_difference": {
            "q_max_abs": float((q0 - q1).abs().amax()),
            "l_max_abs": float((l0 - l1).abs().amax()),
        },
        "leaf1280": paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 24),
        "dense512": benchmark_parent(dense),
        "mixed512": benchmark_parent(mixed),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "leaf_difference": report["leaf_difference"],
        "leaf1280": report["leaf1280"],
        "dense512": report["dense512"],
        "mixed512": report["mixed512"],
    }, indent=2))


if __name__ == "__main__":
    main()
