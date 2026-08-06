"""E1587: share the invariant RHS WMMA staging across TRSM256 warps.

For a fixed triangular panel, every output-column warp consumes the same two
16x16 RHS tiles.  Production redundantly casts/stores those tiles inside every
warp's column-tile loop.  Warp 0 already owns the serial panel solve; it can
publish B0/B1 once before the existing CTA barrier, leaving only A staging per
output warp.  WMMA arithmetic and ordering are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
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
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1587_trsm256_common_b_stage.json"
NAME = "e1587_right_trsm256_common_b_stage"
TARGET = "right_trsm256_wmma_tf32x1_w4"
ORIGINAL_FACTORY = sub._e084_cholesky_kernel
SHARED_BYTES = (256 * 32 + (4 + 2) * 256) * 4
CASES = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._E084_TENSOR_TRSM256_SOURCE
    replacements = (
        (TARGET, NAME),
        (
            "  float* a_hi = stage + (warp * 3 + 0) * TILE;\n"
            "  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n"
            "  float* b1_hi = stage + (warp * 3 + 2) * TILE;",
            "  float* a_hi = stage + warp * TILE;\n"
            "  float* b0_hi = stage + WARPS * TILE;\n"
            "  float* b1_hi = b0_hi + TILE;",
        ),
        (
            "        rhs[column * ROWS + local_row] =\n"
            "            value / factor[column * N + column];\n"
            "      }\n"
            "    }\n"
            "    __syncthreads();",
            "        rhs[column * ROWS + local_row] =\n"
            "            value / factor[column * N + column];\n"
            "      }\n"
            "      // All output-column warps consume the same panel RHS.\n"
            "      // Publish it once while warp 0 still owns local_row.\n"
            "      #pragma unroll\n"
            "      for (int i = 0; i < PANEL; ++i) {\n"
            "        const float value = -wmma::__float_to_tf32(\n"
            "            rhs[(panel + i) * ROWS + local_row]);\n"
            "        if (local_row < 16)\n"
            "          b0_hi[i * 16 + local_row] = value;\n"
            "        else\n"
            "          b1_hi[i * 16 + local_row - 16] = value;\n"
            "      }\n"
            "    }\n"
            "    __syncthreads();",
        ),
        (
            "        const float av = factor[(output_column + i) * N + panel + j];\n"
            "        const float b0 = rhs[(panel + i) * ROWS + j];\n"
            "        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n"
            "        a_hi[index] = wmma::__float_to_tf32(av);\n"
            "        b0_hi[index] = -wmma::__float_to_tf32(b0);\n"
            "        b1_hi[index] = -wmma::__float_to_tf32(b1);",
            "        const float av = factor[(output_column + i) * N + panel + j];\n"
            "        a_hi[index] = wmma::__float_to_tf32(av);",
        ),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"anchor drift: {old[:100]!r} count={text.count(old)}")
        text = text.replace(old, new, 1)
    return text


@functools.cache
def candidate_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@contextmanager
def patched(candidate: bool):
    if not candidate:
        yield
        return

    def factory(name):
        return candidate_kernel() if name == TARGET else ORIGINAL_FACTORY(name)

    sub._e084_cholesky_kernel = factory
    try:
        yield
    finally:
        sub._e084_cholesky_kernel = ORIGINAL_FACTORY


def make_data(spec):
    batch, n, cond, declared, case = spec
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def run(data, candidate):
    with patched(candidate):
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


def paired(data, pairs=16):
    functions = {
        "production": lambda: run(data, False),
        "candidate": lambda: run(data, True),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    savings = [a - b for a, b in zip(samples["production"], samples["candidate"])]
    return {
        "medians_ms": {name: statistics.median(row) for name, row in samples.items()},
        "samples_ms": samples,
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1587 TRSM256 common RHS WMMA staging",
        "submission_sha256": digest(),
        "production_shared_bytes": sub._E084_TENSOR_TRSM256_SHARED,
        "candidate_required_shared_bytes": SHARED_BYTES,
        "default_queue_only": True,
        "cases": {},
    }
    total_log_speedup = 0.0
    all_safe = True
    for label, spec in CASES.items():
        data = make_data(spec)
        old = run(data, False)
        new = run(data, True)
        torch.cuda.synchronize()
        equality = {
            "vectors_bitwise": bool(torch.equal(old[0], new[0])),
            "values_bitwise": bool(torch.equal(old[1], new[1])),
            "vectors_max_abs": float((old[0] - new[0]).abs().amax()),
            "values_max_abs": float((old[1] - new[1]).abs().amax()),
        }
        checker = list(check_implementation(data, new))
        safe = bool(checker[0] and equality["vectors_bitwise"] and equality["values_bitwise"])
        all_safe &= safe
        timing = paired(data) if safe else None
        if timing is not None:
            old_ms = timing["medians_ms"]["production"]
            new_ms = timing["medians_ms"]["candidate"]
            total_log_speedup += __import__("math").log(old_ms / new_ms)
        result["cases"][label] = {
            "spec": list(spec),
            "safe": safe,
            "equality": equality,
            "checker": checker,
            "timing": timing,
        }
        print(label, safe, checker, timing, flush=True)
        del data, old, new
        torch.cuda.empty_cache()
    result["hot4_log_speedup_sum"] = total_log_speedup
    result["projected_full13_geomean_factor"] = __import__("math").exp(-total_log_speedup / 13.0)
    result["all_safe"] = all_safe
    result["decision"] = (
        "CONTINUE_FULL13"
        if all_safe and total_log_speedup >= 0.02
        else "NO_GO_PARENT_GATE"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "all_safe": all_safe,
        "hot4_log_speedup_sum": total_log_speedup,
        "projected_full13_geomean_factor": result["projected_full13_geomean_factor"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
