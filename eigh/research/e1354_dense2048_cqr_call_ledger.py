"""E1354: source-locked dense2048 CQR/POTRF/TRSM call ownership ledger."""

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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1354_dense2048_cqr_call_ledger.json"
WRAPPED = (
    "spectral_split_fast_cholesky",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e084_factor512",
    "_e084_solve512",
    "_e503_large_dense_recursive512_leaf",
)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def tensor_shapes(args):
    return [list(arg.shape) for arg in args if isinstance(arg, torch.Tensor)]


@torch.no_grad()
def ledger(data):
    stack = []
    ordinal = {name: 0 for name in WRAPPED}
    calls = []
    launches = []
    originals = {}

    for name in WRAPPED:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            call_id = ordinal[__name]
            ordinal[__name] += 1
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            label = f"{__name}#{call_id}:{shape}"
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            stack.append(label)
            try:
                output = __original(*args, **kwargs)
            finally:
                stack.pop()
            end.record()
            calls.append(
                {
                    "name": __name,
                    "call_id": call_id,
                    "shape": shape,
                    "passes": kwargs.get("passes"),
                    "ridge": kwargs.get("ridge"),
                    "final_ridge": kwargs.get("final_ridge"),
                    "gram_precision": kwargs.get("gram_precision"),
                    "begin": begin,
                    "end": end,
                }
            )
            return output

        setattr(sub, name, wrapped)

    original_launch = sub._FastCUDAKernel.launch
    original_launch_pdl = sub._FastCUDAKernel.launch_pdl

    def record_launch(kernel, grid, block, args, shared_mem, pdl):
        name = kernel._func_name
        target = "trsm256" in name or "potrf256" in name
        if not target:
            return None
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        launches.append(
            {
                "name": name,
                "grid": list(grid),
                "block": list(block),
                "shared_mem": int(shared_mem),
                "pdl": pdl,
                "tensor_shapes": tensor_shapes(args),
                "context": list(stack),
                "begin": begin,
                "end": end,
            }
        )
        return end

    def launch(kernel, grid, block, args, shared_mem=0):
        end = record_launch(kernel, grid, block, args, shared_mem, False)
        original_launch(kernel, grid, block, args, shared_mem)
        if end is not None:
            end.record()

    def launch_pdl(kernel, grid, block, args, shared_mem=0):
        end = record_launch(kernel, grid, block, args, shared_mem, True)
        original_launch_pdl(kernel, grid, block, args, shared_mem)
        if end is not None:
            end.record()

    sub._FastCUDAKernel.launch = launch
    sub._FastCUDAKernel.launch_pdl = launch_pdl
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._FastCUDAKernel.launch = original_launch
        sub._FastCUDAKernel.launch_pdl = original_launch_pdl
        for name, original in originals.items():
            setattr(sub, name, original)

    serialized_calls = []
    for call in calls:
        row = {key: value for key, value in call.items() if key not in ("begin", "end")}
        row["milliseconds"] = float(call["begin"].elapsed_time(call["end"]))
        serialized_calls.append(row)
    serialized_launches = []
    for launch_row in launches:
        row = {key: value for key, value in launch_row.items() if key not in ("begin", "end")}
        row["milliseconds"] = float(launch_row["begin"].elapsed_time(launch_row["end"]))
        serialized_launches.append(row)
    return output, serialized_calls, serialized_launches


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    parent_samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(9)]
    output, calls, launches = ledger(data)
    totals = {}
    for row in launches:
        totals[row["name"]] = totals.get(row["name"], 0.0) + row["milliseconds"]
    result = {
        "experiment": "E1354 dense2048 CQR/POTRF/TRSM call ownership ledger",
        "submission_sha256": digest,
        "parent_median_ms": statistics.median(parent_samples),
        "parent_samples_ms": parent_samples,
        "checker": list(check_implementation(data, output)),
        "launch_totals_ms": totals,
        "calls": calls,
        "launches": launches,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "parent_median_ms": result["parent_median_ms"],
                "checker": result["checker"],
                "launch_totals_ms": totals,
                "calls": calls,
                "launches": launches,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
