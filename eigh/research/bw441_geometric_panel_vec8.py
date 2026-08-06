"""Warp-width retile for the geometric1024 compact-WY QR panels.

The four rank-384 completion panels are already CUDA, cluster2, DSM and TMA.
Their remaining dominant cost is twelve warps per CTA with four live columns
per warp.  This experiment uses the source's existing eight-column path with
six warps/CTA, preserving the Householder order and shared-memory layout.
"""

from __future__ import annotations

import contextlib
import functools
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw440_geometric_completion_profile import make_seed
from utils import clear_l2_cache


def candidate_source(right: bool) -> tuple[str, tuple[str, ...]]:
    source = sub._n1024_rhh_direct_source(right)
    names = []
    for index, rows in enumerate((1024, 928, 832, 736)):
        old = f"qr2_gau_n1024_p{index}"
        new = f"bw441_gau_n1024_p{index}_{'r' if right else 'l'}_v8"
        names.append(new)
        source = source.replace(old, new, 1)
        old_call = f"qr2_gau_panel_body<{rows}, 96, 1024, 4>"
        new_call = f"qr2_gau_panel_body<{rows}, 96, 1024, 8>"
        if source.count(old_call) != 1:
            raise RuntimeError(f"panel wrapper changed: {old_call}")
        source = source.replace(old_call, new_call, 1)
    # Only p0..p3 use the 384-thread launch bound in this source.
    if source.count("__launch_bounds__(384, 1)") != 4:
        raise RuntimeError("early-panel launch-bound count changed")
    source = source.replace("__launch_bounds__(384, 1)",
                            "__launch_bounds__(192, 2)")
    return source, tuple(names)


@functools.cache
def candidate_kernels(right: bool):
    source, names = candidate_source(right)
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


def candidate_leaf_factor(
    h, tau, index: int, offset: int, parent_v, parent_h, right: bool
):
    batch = int(h.shape[0])
    rows = 1024 - int(offset)
    panel = h[:, offset:, offset:offset + 96]
    panel_tau = tau[:, offset:offset + 96]
    candidate_kernels(right)[index].launch(
        grid=(batch * 2, 1, 1), block=(192, 1, 1),
        shared_mem=(rows * 48 + 96) * 4 + 96 * 8,
        args=[panel, panel, panel_tau, parent_v, parent_h],
    )
    if right:
        v = parent_v[:, 96:, 96:]
        vh = parent_h[:, 96:, 96:]
    else:
        v = parent_v[:, :, :96]
        vh = parent_h[:, :, :96]
    gram = torch.bmm(vh.transpose(1, 2), vh, out_dtype=torch.float32)
    tt = torch.empty_like(gram)
    sub._n352_gau_t_kernels()[1].launch(
        grid=(batch, 1, 1), block=(512, 1, 1), shared_mem=36864,
        args=[gram, panel_tau, tt, int(tau.stride(0))],
    )
    mid = torch.bmm(gram[:, 64:, :64], tt[:, :64, :64])
    torch.baddbmm(
        tt[:, 64:, :64], tt[:, 64:, 64:], mid,
        beta=0.0, alpha=-1.0, out=tt[:, 64:, :64],
    )
    return v, vh, tt


@contextlib.contextmanager
def patched():
    original = sub._n1024_rhh_leaf_factor
    sub._n1024_rhh_leaf_factor = candidate_leaf_factor
    try:
        yield
    finally:
        sub._n1024_rhh_leaf_factor = original


@torch.no_grad()
def completion(seed: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.compact_wy_orthogonalize_1024x384(
            None, seed, complete=True, newton_steps=1,
            newton_precision="high", paired_replay=True,
        )
    with patched():
        return sub.compact_wy_orthogonalize_1024x384(
            None, seed, complete=True, newton_steps=1,
            newton_precision="high", paired_replay=True,
        )


def paired(baseline, candidate, pairs: int) -> dict[str, object]:
    for _ in range(3):
        baseline(); candidate()
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    for pair in range(pairs):
        order = ("baseline", "candidate") if pair % 2 == 0 else (
            "candidate", "baseline"
        )
        for label in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            (baseline if label == "baseline" else candidate)()
            end.record(); end.synchronize()
            samples[label].append(begin.elapsed_time(end))
    a = statistics.median(samples["baseline"])
    b = statistics.median(samples["candidate"])
    deltas = [y - x for x, y in zip(samples["baseline"], samples["candidate"])]
    return {
        "samples_ms": samples,
        "baseline_median_ms": a,
        "candidate_median_ms": b,
        "median_delta_ms": b - a,
        "median_paired_delta_ms": statistics.median(deltas),
        "speedup": a / b,
        "faster_pairs": sum(y < x for x, y in zip(
            samples["baseline"], samples["candidate"])),
        "pairs": pairs,
    }


@torch.no_grad()
def main() -> None:
    seed = make_seed()
    reference = completion(seed, False)
    output = completion(seed, True)
    torch.cuda.synchronize()
    difference = (output - reference).abs()
    gram = output.mT @ output
    identity = torch.eye(1024, device=output.device)
    numerical = {
        "amax_vs_baseline": float(difference.amax()),
        "mean_vs_baseline": float(difference.mean()),
        "orthogonality_max": float((gram - identity).abs().amax()),
        "finite": bool(torch.isfinite(output).all()),
    }
    isolated = paired(
        lambda: completion(seed, False),
        lambda: completion(seed, True),
        20,
    )
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "candidate": "early n1024 cluster2 QR panels: vec4/12 warps -> vec8/6 warps",
        "numerical": numerical,
        "isolated_completion": isolated,
    }
    print("numerical", numerical, flush=True)
    print("isolated", isolated, flush=True)
    if not numerical["finite"] or isolated["speedup"] < 1.03:
        result["decision"] = "kill: isolated completion speedup below 3%"
    else:
        data = generate_input(
            60, 1024, 0, benchmark_input_seed(780007),
            "lapack_dense_geometric_spectrum",
        )
        def parent(candidate: bool):
            if not candidate:
                return sub.custom_kernel(data)
            with patched():
                return sub.custom_kernel(data)
        candidate_output = parent(True)
        result["parent_correctness"] = check_implementation(data, candidate_output)
        if result["parent_correctness"][0]:
            result["parent"] = paired(
                lambda: parent(False), lambda: parent(True), 12
            )
            result["decision"] = "parent A/B complete"
        else:
            result["decision"] = "kill: parent correctness"
        print("parent", result.get("parent"), result["parent_correctness"], flush=True)
    path = Path("results/bw441_geometric_panel_vec8.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
