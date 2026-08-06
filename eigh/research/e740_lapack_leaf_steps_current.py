"""Current-stack audit of LAPACK n128 inverse-iteration depth."""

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
from research import e724_lapack_rank96_post_integration as base


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
ORIGINAL_SOLVE_ACCESSOR = sub._e196_lapack_n128_solve_kernel
RESULT_PATH = ROOT / "results/e740_lapack_leaf_steps_current.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def solve_kernel(steps: int):
    name = f"e740_lapack_n128_solve_s{steps}_parallel_mgs"
    source = (
        sub._e196_lapack_n128_solve_source()
        .replace("step < 18", f"step < {steps}")
        .replace(sub._E196_N128_SOLVE_NAME, name)
    )
    if f"step < {steps}" not in source:
        raise RuntimeError("n128 solve step anchor changed")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched_steps(steps: int):
    sub._e196_lapack_n128_solve_kernel = (
        ORIGINAL_SOLVE_ACCESSOR if steps == 18 else lambda: solve_kernel(steps)
    )
    try:
        yield
    finally:
        sub._e196_lapack_n128_solve_kernel = ORIGINAL_SOLVE_ACCESSOR


@torch.no_grad()
def audit(data: torch.Tensor, steps: int) -> dict:
    with patched_steps(steps):
        return base.audit_integrated(data)


def masks(record: dict) -> dict:
    return {
        "risk_top16": record["raw"]["risk_top16_indices"],
        "guarded_hard": record["guarded"]["hard_fallback_indices"],
        "certified_hard": record["certified"]["hard_fallback_indices"],
        "outer": record["certified"]["outer_certificate_indices"],
    }


def safe(production: dict, candidate: dict) -> bool:
    return bool(
        candidate["raw"]["finite"]
        and candidate["raw"]["risk_finite"]
        and candidate["raw"]["strict"] == production["raw"]["strict"]
        and candidate["guarded"]["strict"]
        and candidate["guarded"]["finite"]
        and candidate["certified"]["strict"]
        and candidate["certified"]["finite"]
        and masks(candidate) == masks(production)
    )


@torch.no_grad()
def parent(data: torch.Tensor, steps: int):
    with patched_steps(steps):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    base.clear_l2_cache()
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
def paired(data: torch.Tensor, steps: int, pairs: int = 32) -> dict:
    production = lambda: parent(data, 18)
    candidate = lambda: parent(data, steps)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", production), ("candidate", candidate))
        if index % 2:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
        print(
            f"steps={steps} pair={index + 1:02d}/{pairs} "
            f"prod={row['production']:.6f} cand={row['candidate']:.6f} "
            f"save={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "samples_ms": samples,
        "median_ms": {
            key: statistics.median(values) for key, values in samples.items()
        },
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("default CUDA stream required")
    result = {
        "experiment": "E740 current LAPACK n128 leaf step depth",
        "submission_sha256": EXPECTED_HASH,
        "screens": {},
        "selected_steps": None,
    }
    actual = base.matrix_for()
    cases = [("actual", actual)] + [
        (f"rotation_{rotation}", base.matrix_for(rotation))
        for rotation in base.ROTATIONS
    ]
    production = {label: audit(data, 18) for label, data in cases}
    selected = None
    for steps in (15, 16, 17):
        rows = []
        all_safe = True
        for label, data in cases:
            candidate = audit(data, steps)
            local_safe = safe(production[label], candidate)
            rows.append(
                {
                    "label": label,
                    "production": production[label],
                    "candidate": candidate,
                    "mask_parity": masks(candidate) == masks(production[label]),
                    "safe": local_safe,
                }
            )
            all_safe = all_safe and local_safe
            print(
                f"steps={steps} {label} safe={local_safe} "
                f"guarded={candidate['guarded']['checker']} "
                f"masks={masks(candidate)}",
                flush=True,
            )
        result["screens"][str(steps)] = {
            "all_safe": all_safe,
            "cases": rows,
        }
        if all_safe:
            selected = steps
            break
    result["selected_steps"] = selected
    if selected is not None:
        result["parent32"] = paired(actual, selected)
        timing = result["parent32"]
        result["decision"] = (
            "GO"
            if timing["median_paired_saving_ms"] >= 0.3
            and timing["candidate_wins"] >= 20
            else "NO_GO_PARENT"
        )
    else:
        result["decision"] = "NO_GO_CORRECTNESS"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_steps": selected,
                "parent32": result.get("parent32"),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
