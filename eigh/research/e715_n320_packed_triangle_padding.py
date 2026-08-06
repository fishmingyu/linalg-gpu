"""B200 shared-memory layout screen for the direct n320 reducer.

The production reducer stores the lower triangle as tightly packed rows.
This research-only screen adds a small row skew (1/2/4/8 floats) to decorrelate
the row-dependent packed addresses across shared-memory banks.  Householder
algebra, CTA ownership, reduction order, solve, and replay remain unchanged.
"""

from __future__ import annotations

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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
GPU1_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e715_n320_packed_triangle_padding.json"
LOG = ROOT / "results/e715_n320_packed_triangle_padding.log"
N = 320
TRI = N * (N + 1) // 2
B = 4
PADS = (1, 2, 4, 8)
PAIRS = 20


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(f"hash drift at {stage}: {actual}")


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != GPU1_UUID:
        raise RuntimeError(f"wrong physical GPU1: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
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
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU1 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "logical_device": device,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "shared_memory_per_block_optin": int(
            props.shared_memory_per_block_optin
        ),
    }


def shared_bytes(pad: int) -> int:
    return (
        TRI + pad * N + 2 * B * N + N + 32 + 2 * B
    ) * 4


@functools.cache
def padded_kernel(pad: int):
    if pad not in PADS:
        raise ValueError(pad)
    name = f"e715_reduce320_packed_pad{pad}"
    source = sub._e147_reduce320_source()
    constants = "constexpr int N=320,TRI=N*(N+1)/2,B=4;"
    replacement = (
        "constexpr int N=320,TRI=N*(N+1)/2,B=4;\n"
        f"constexpr int PAD={pad},TRI_STORAGE=TRI+PAD*N;\n"
        "__device__ __forceinline__ int pidx(int row,int column){\n"
        " return row*(row+1)/2+column+row*PAD;\n"
        "}"
    )
    if source.count(constants) != 1:
        raise RuntimeError("reducer constants changed")
    source = source.replace(constants, replacement, 1)
    if source.count("float*a=sm,*V=a+TRI,") != 1:
        raise RuntimeError("packed storage anchor changed")
    source = source.replace(
        "float*a=sm,*V=a+TRI,", "float*a=sm,*V=a+TRI_STORAGE,", 1
    )
    replacements = {
        "a[row*(row+1)/2+tid]": "a[pidx(row,tid)]",
        "a[row*(row+1)/2+col]": "a[pidx(row,col)]",
        "a[col*(col+1)/2+col]": "a[pidx(col,col)]",
        "a[rr*(rr+1)/2+cc]": "a[pidx(rr,cc)]",
        "a[gr*(gr+1)/2+gc]": "a[pidx(gr,gc)]",
        "a[(N-1)*N/2+N-2]": "a[pidx(N-1,N-2)]",
        "a[(N-2)*(N-1)/2+N-2]": "a[pidx(N-2,N-2)]",
        "a[(N-1)*N/2+N-1]": "a[pidx(N-1,N-1)]",
    }
    expected = {
        "a[row*(row+1)/2+tid]": 1,
        "a[row*(row+1)/2+col]": 1,
        "a[col*(col+1)/2+col]": 1,
        "a[rr*(rr+1)/2+cc]": 1,
        "a[gr*(gr+1)/2+gc]": 4,
        "a[(N-1)*N/2+N-2]": 1,
        "a[(N-2)*(N-1)/2+N-2]": 1,
        "a[(N-1)*N/2+N-1]": 1,
    }
    for old, new in replacements.items():
        count = source.count(old)
        if count != expected[old]:
            raise RuntimeError(
                f"packed address anchor {old!r}: {count} != {expected[old]}"
            )
        source = source.replace(old, new)
    if source.count(sub._E147_REDUCE320_NAME) != 1:
        raise RuntimeError("reducer symbol changed")
    source = source.replace(sub._E147_REDUCE320_NAME, name, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def capture_projected(parent: torch.Tensor) -> torch.Tensor:
    original = sub.owned_eigh_n320
    captured = []

    def wrapper(matrix: torch.Tensor):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(parent)
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = original
    if len(captured) != 1:
        raise RuntimeError(f"projected capture count: {len(captured)}")
    return captured[0]


class ReductionBuffers:
    def __init__(self, projected: torch.Tensor):
        batch = projected.shape[0]
        self.projected = projected
        self.saved = torch.empty_like(projected)
        self.diagonal = torch.empty((batch, N), device=projected.device)
        self.off_diagonal = torch.empty_like(self.diagonal)
        self.timers = torch.empty(
            (batch, 5), device=projected.device, dtype=torch.int64
        )

    def production(self):
        sub._e147_reduce320_kernel().launch(
            (self.projected.shape[0], 1, 1),
            (1024, 1, 1),
            (
                self.projected,
                self.saved,
                self.diagonal,
                self.off_diagonal,
                self.timers,
            ),
            shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
        return self.saved

    def candidate(self, pad: int):
        padded_kernel(pad).launch(
            (self.projected.shape[0], 1, 1),
            (1024, 1, 1),
            (
                self.projected,
                self.saved,
                self.diagonal,
                self.off_diagonal,
                self.timers,
            ),
            shared_mem=shared_bytes(pad),
        )
        return self.saved


@torch.no_grad()
def padded_leaf(matrix: torch.Tensor, pad: int):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    padded_kernel(pad).launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=shared_bytes(pad),
    )
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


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
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        old_samples.append(row["production"])
        new_samples.append(row["candidate"])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    lines = []
    before = environment("start")
    parent = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    projected = capture_projected(parent)
    if projected.shape != (331, N, N):
        raise RuntimeError(f"unexpected projected shape: {projected.shape}")
    buffers = ReductionBuffers(projected)

    rows = []
    for pad in PADS:
        if shared_bytes(pad) > before["shared_memory_per_block_optin"]:
            raise RuntimeError(f"pad {pad} exceeds opt-in shared-memory limit")
        # Compile before timing and validate the complete leaf because the
        # standalone projected checker is outside the public parent domain.
        candidate_output = padded_leaf(projected, pad)
        production_output = sub.owned_eigh_n320(projected)
        torch.cuda.synchronize()
        finite = bool(
            torch.isfinite(candidate_output[0]).all().item()
            and torch.isfinite(candidate_output[1]).all().item()
        )
        values_max_abs = float(
            (candidate_output[1] - production_output[1]).abs().amax().item()
        )
        vectors_abs_max = float(
            (
                candidate_output[0].abs() - production_output[0].abs()
            ).abs().amax().item()
        )
        del candidate_output, production_output
        timing = paired(
            buffers.production,
            lambda pad=pad: buffers.candidate(pad),
            PAIRS,
            f"pad{pad}",
            lines,
        )
        rows.append(
            {
                "pad_floats_per_row": pad,
                "shared_bytes": shared_bytes(pad),
                "complete_leaf_finite": finite,
                "leaf_values_max_abs_difference": values_max_abs,
                "leaf_vector_abs_max_difference": vectors_abs_max,
                "reduction_timing": timing,
            }
        )
        watchdog(f"pad{pad}_complete")

    best = max(
        rows,
        key=lambda row: row["reduction_timing"]["paired_saving_median_ms"],
    )
    # Only spend parent/rotation budget if the isolated reducer has a real,
    # consistent signal.  A sub-0.05 ms layout effect cannot satisfy the
    # parent integration threshold after solve and replay are restored.
    promising = bool(
        best["complete_leaf_finite"]
        and best["reduction_timing"]["paired_saving_median_ms"] >= 0.05
        and best["reduction_timing"]["candidate_faster_pairs"] >= 14
    )
    parent_check = None
    if promising:
        pad = best["pad_floats_per_row"]
        original = sub.owned_eigh_n320
        sub.owned_eigh_n320 = lambda matrix: padded_leaf(matrix, pad)
        try:
            candidate_parent = sub.custom_kernel(parent)
            torch.cuda.synchronize()
        finally:
            sub.owned_eigh_n320 = original
        parent_check = check_implementation(parent, candidate_parent)
        del candidate_parent

    after = environment("finish")
    result = {
        "experiment": "E715 B200 n320 packed-triangle shared row padding",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": before,
        "environment_after": after,
        "projected_shape": list(projected.shape),
        "candidate": (
            "same block4 Householder reducer and 1024-thread CTA; only packed "
            "triangle shared-memory row skew changes"
        ),
        "rows": rows,
        "best_pad": best["pad_floats_per_row"],
        "best_reduction_paired_saving_ms": best["reduction_timing"][
            "paired_saving_median_ms"
        ],
        "promising_stage_gate": promising,
        "parent_check_if_promising": parent_check,
        "decision": (
            "CONTINUE_PARENT_GATE" if promising else "NO_GO_LAYOUT_SCREEN"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines.append(
        f"decision={result['decision']} best_pad={result['best_pad']} "
        f"saving={result['best_reduction_paired_saving_ms']:+.6f}"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": result["decision"],
                "best_pad": result["best_pad"],
                "best_saving_ms": result[
                    "best_reduction_paired_saving_ms"
                ],
                "rows": [
                    {
                        "pad": row["pad_floats_per_row"],
                        "shared_bytes": row["shared_bytes"],
                        "finite": row["complete_leaf_finite"],
                        "value_diff": row["leaf_values_max_abs_difference"],
                        "vector_abs_diff": row[
                            "leaf_vector_abs_max_difference"
                        ],
                        "timing": row["reduction_timing"],
                    }
                    for row in rows
                ],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
