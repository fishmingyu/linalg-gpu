"""Fused per-row finite flag scan for the dense512 final guard."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import b200_dense512_final_finite_guard as exp
from reference import check_implementation
from utils import clear_l2_cache


RESULT_PATH = ROOT / "results/b200_dense512_fused_finite_guard.json"
BLOCKS = (1024, 2048, 4096, 8192)


@triton.jit
def _nonfinite_row_flags_kernel(
    vectors,
    values,
    flags,
    chunks_per_row: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    q_elements: tl.constexpr = N * N
    total: tl.constexpr = N * N + N
    q_mask = offsets < q_elements
    l_mask = (offsets >= q_elements) & (offsets < total)
    q = tl.load(
        vectors + row * q_elements + offsets,
        mask=q_mask,
        other=0.0,
    )
    l = tl.load(
        values + row * N + offsets - q_elements,
        mask=l_mask,
        other=0.0,
    )
    value = tl.where(q_mask, q, l)
    valid = q_mask | l_mask
    # Both NaN comparisons are false; infinities exceed finite FP32 range.
    finite = (value <= 3.402823466e38) & (value >= -3.402823466e38)
    bad = tl.max(tl.where(valid & ~finite, 1, 0), axis=0)
    tl.atomic_or(flags + row, bad)


def fused_finite_rows(vectors, values, block=4096):
    batch, n, _ = vectors.shape
    total = n * n + n
    chunks = triton.cdiv(total, block)
    flags = torch.zeros(batch, device=vectors.device, dtype=torch.int32)
    _nonfinite_row_flags_kernel[(batch, chunks)](
        vectors,
        values,
        flags,
        chunks_per_row=chunks,
        N=n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return flags == 0


def scan(vectors, values, block):
    finite = fused_finite_rows(vectors, values, block)
    return bool((~finite).any().item())


def scan_timing(vectors, values, block, pairs=24):
    scan(vectors, values, block)
    torch.cuda.synchronize()
    samples = []
    for _ in range(pairs):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        failed = scan(vectors, values, block)
        end.record()
        end.synchronize()
        if failed:
            raise RuntimeError("normal output unexpectedly non-finite")
        samples.append(float(begin.elapsed_time(end)))
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    environment = exp.environment()
    actual = exp.matrix_for()
    production = exp.parent(actual, False)
    scans = {
        str(block): scan_timing(production[0], production[1], block)
        for block in BLOCKS
    }
    best_block = min(BLOCKS, key=lambda block: scans[str(block)]["median_ms"])

    original_finite_rows = exp.finite_rows
    original_guard = exp.NORMAL_GUARD
    exp.finite_rows = lambda vectors, values: fused_finite_rows(
        vectors, values, best_block
    )
    exp.NORMAL_GUARD = exp.make_guarded_dense()
    try:
        candidate = exp.parent(actual, True)
        actual_result = {
            "checker": check_implementation(actual, candidate),
            "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
            "values_bitwise": bool(torch.equal(production[1], candidate[1])),
            "all_finite": bool(
                exp.finite_rows(candidate[0], candidate[1]).all().item()
            ),
        }
        rotations = []
        for seed in exp.ROTATIONS:
            rotated = exp.matrix_for(seed)
            output = exp.parent(rotated, True)
            checker = check_implementation(rotated, output)
            rotations.append(
                {
                    "global_seed": seed,
                    "checker": checker,
                    "all_finite": bool(
                        exp.finite_rows(output[0], output[1]).all().item()
                    ),
                }
            )
            print(f"rotation={seed} checker={checker}", flush=True)
            del rotated, output
            exp.assert_hash(f"fused_rotation_{seed}")

        exp.NORMAL_GUARD.events.clear()
        parent32 = exp.paired(
            {
                "production": lambda: exp.parent(actual, False),
                "candidate": lambda: exp.parent(actual, True),
            },
            32,
            "fused_parent",
        )
        normal_events = list(exp.NORMAL_GUARD.events)
        safe_injection = exp.injection_case(
            actual, row=17, inject_safe=False
        )
        exact_injection = exp.injection_case(
            actual, row=23, inject_safe=True
        )
    finally:
        exp.finite_rows = original_finite_rows
        exp.NORMAL_GUARD = original_guard

    rotations_ok = bool(
        len(rotations) == len(exp.ROTATIONS)
        and all(row["checker"][0] and row["all_finite"] for row in rotations)
    )
    injection_ok = bool(
        safe_injection["checker"][0]
        and safe_injection["all_finite"]
        and safe_injection["unaffected_vectors_bitwise"]
        and safe_injection["event"]["safe_rows"] == 1
        and safe_injection["event"]["exact_rows"] == 0
        and exact_injection["checker"][0]
        and exact_injection["all_finite"]
        and exact_injection["unaffected_vectors_bitwise"]
        and exact_injection["event"]["safe_rows"] == 1
        and exact_injection["event"]["exact_rows"] == 1
    )
    result = {
        "experiment": "B200 dense512 fused final finite guard",
        "submission_sha256": exp.EXPECTED_HASH,
        "submission_modified": False,
        "environment": environment,
        "scan_sweep": scans,
        "best_block": best_block,
        "actual": actual_result,
        "rotations": rotations,
        "rotations_ok": rotations_ok,
        "parent32": parent32,
        "normal_guard_events": normal_events,
        "safe_injection": safe_injection,
        "exact_injection": exact_injection,
        "injection_ok": injection_ok,
        "decision": (
            "PROMOTE_FUSED_FINAL_FINITE_GUARD"
            if actual_result["checker"][0]
            and actual_result["all_finite"]
            and rotations_ok
            and injection_ok
            else "NO_GO_FUSED_GUARD"
        ),
        "submission_sha256_at_finish": exp.source_hash(),
    }
    if result["submission_sha256_at_finish"] != exp.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during fused guard audit")
    RESULT_PATH.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "scan_sweep": scans,
                "best_block": best_block,
                "actual": actual_result,
                "rotations_ok": rotations_ok,
                "parent32": parent32,
                "injection_ok": injection_ok,
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
