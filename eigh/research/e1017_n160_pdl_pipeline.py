"""Per-matrix-ready PDL overlap for the shared n160 exact leaf."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1015_n320_pdl_pipeline import launch_pdl
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1017_n160_pdl_pipeline_78da4b49.json"
REDUCE_NAME = "e1017_reduce160_block2_pdl_ready"
SOLVE_NAME = "e1017_solve160_pdl_ready"
ORIGINAL = sub._e107_eigh160


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def add_reducer_protocol(source):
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


def add_solver_protocol(source):
    anchor = """  const int tid = threadIdx.x;
  const int first_row = rank * HALF;"""
    wait = """  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;"""
    if source.count(anchor) != 1:
        raise RuntimeError("solver entry changed")
    return source.replace(anchor, wait, 1)


def build_kernels():
    reduce_source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=160,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, REDUCE_NAME)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(384,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<12?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=16,ROWS=24;")
    )
    reduce_source = add_reducer_protocol(reduce_source)
    solve_source = sub._e107_solve160_source().replace(
        sub._E107_SOLVE160_NAME, SOLVE_NAME
    ).replace("step < 24", "step < 22")
    solve_source = sub._parallelize_n176_adjacent_mgs(solve_source)
    if solve_source.count("local_eigen += 16") != 1:
        raise RuntimeError("n160 MGS stride changed")
    solve_source = solve_source.replace("local_eigen += 16", "local_eigen += 24", 1)
    solve_source = add_solver_protocol(solve_source)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    REDUCE.launch(
        (batch, 1, 1), (384, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E1008_REDUCE160_BLOCK2_SHARED,
    )
    launch_pdl(
        SOLVE, (batch * 2, 1, 1), (384, 1, 1),
        (saved, diagonal, off, vectors, values, timers), 56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e107_eigh160 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    value = fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), value


def paired(fn0, fn1, repeats=16):
    for _ in range(3):
        fn0(); fn1()
    rows = []
    for index in range(repeats):
        order = (("base", fn0), ("candidate", fn1))
        if index & 1:
            order = order[::-1]
        row = {}
        for name, fn in order:
            row[name] = elapsed(fn)[0]
        rows.append(row)
    base = [row["base"] for row in rows]
    cand = [row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(cand),
        "paired_saving_median_ms": statistics.median(a - b for a, b in zip(base, cand)),
        "wins": sum(b < a for a, b in zip(base, cand)),
        "repeats": repeats,
    }


def benchmark_parent(case, seed):
    data = generate_input(
        case["batch"],
        case["n"],
        case["cond"],
        benchmark_input_seed(seed),
        case.get("case", "dense"),
    )
    result = paired(
        lambda: sub.custom_kernel(data),
        lambda: parent(data),
        repeats=12,
    )
    q, l = parent(data)
    result["checker"] = check_implementation(data, (q, l))
    return result


def parent(data):
    with patched(True):
        return sub.custom_kernel(data)


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    torch.manual_seed(1017)
    raw = torch.randn((1280, 160, 160), device="cuda")
    leaves = 0.5 * (raw + raw.mT)
    q0, l0 = ORIGINAL(leaves)
    q1, l1 = candidate(leaves)
    report = {
        "experiment": "E1017 n160 per-matrix-ready PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "leaf_diff": {
            "q_max": (q0 - q1).abs().max().item(),
            "l_max": (l0 - l1).abs().max().item(),
        },
        "leaf1280": paired(lambda: ORIGINAL(leaves), lambda: candidate(leaves), 20),
        "dense512": benchmark_parent({"batch": 640, "n": 512, "cond": 2}, 1029),
        "mixed512": benchmark_parent(
            {"batch": 640, "n": 512, "cond": 2, "case": "mixed"}, 770001
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
