"""E899: additionally quantize the sparse-WY reflector Gram inputs."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import linecache
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e892_mixed1024_fp16_replay as replay
from research import e896_mixed1024_fp16_operator as base
from utils import clear_l2_cache


EXPECTED_HASH = "ab90c7b18175e501e5b2ae5a8949aa01a6359698b8a70938c256d0b3b11417b8"
OUTPUT = ROOT / "results/e899_mixed1024_allhalf_operator_ab90c7b1.json"


source = inspect.getsource(base._fp16_operator_builder.fn)
source = source.replace(
    "def _fp16_operator_builder(", "def _allhalf_operator_builder(", 1
)
old = '''    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    gram = tl.dot(
        tl.trans(vectors), vectors, input_precision="ieee"
    )'''
new = '''    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    vectors16 = vectors.to(tl.float16)
    gram = tl.dot(
        tl.trans(vectors16), vectors16, out_dtype=tl.float32
    )'''
if source.count(old) != 1:
    raise RuntimeError("reflector Gram anchor changed")
source = source.replace(old, new, 1).replace(
    "\n    vectors16 = vectors.to(tl.float16)\n    weighted = tl.dot(",
    "\n    weighted = tl.dot(",
    1,
)
namespace = {"triton": triton, "tl": tl}
generated_filename = "<e899_allhalf_operator_builder>"
linecache.cache[generated_filename] = (
    len(source), None, source.splitlines(True), generated_filename
)
exec(compile(source, generated_filename, "exec"), namespace)
_allhalf_operator_builder = namespace["_allhalf_operator_builder"]


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float16
    )
    _allhalf_operator_builder[(batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    replay._fp16_sparse_wy1024_replay[(batch, 16)](
        output, operators, block_cols=64, num_warps=4, num_stages=1
    )
    return output


@contextmanager
def patched(enabled: bool):
    original = sub._e549_sparse_wy1024_replay
    if enabled:
        sub._e549_sparse_wy1024_replay = candidate_replay
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = original


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(functions, pairs=16):
    for function in functions.values(): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}; savings = []
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names)); local = {}
        for name in order:
            local[name] = elapsed(functions[name]); samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "samples_ms": samples,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED_HASH: raise RuntimeError(f"source drift: {observed}")
    torch.cuda.set_device(0)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    vectors, reflectors = replay.prepare_replay(data)
    candidate_replay(vectors, reflectors); torch.cuda.synchronize()
    result = {
        "experiment": "E899 all-half sparse-WY operator builder",
        "submission_sha256": observed,
        "stage": paired({
            "production": lambda: sub._e549_sparse_wy1024_replay(vectors, reflectors),
            "candidate": lambda: candidate_replay(vectors, reflectors),
        }),
    }
    production, candidate = parent(data, False), parent(data, True)
    result["production_checker"] = list(check_implementation(data, production))
    result["candidate_checker"] = list(check_implementation(data, candidate))
    result["finite"] = bool(torch.isfinite(candidate[0]).all() and torch.isfinite(candidate[1]).all())
    result["parent"] = None
    if result["candidate_checker"][0] and result["stage"]["median_paired_saving_ms"] >= 0.1:
        result["parent"] = paired({
            "production": lambda: parent(data, False),
            "candidate": lambda: parent(data, True),
        })
    result["decision"] = "CONTINUE" if result["parent"] else "CLOSE"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
