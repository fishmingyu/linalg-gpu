"""E1489: locality-preserving p=2 B32 packet by interleaved similarities.

E995a grouped two adjacent column sweeps into same-spatial operators, but its
"local" implementation applied every left action before every right action.
The one-row overlap then propagated fill through the full spatial chain.
Apply each operator as a complete similarity, high spatial block to low:

    A <- Q_s.T @ A @ Q_s

This has the same ordered product as the global implementation, while the
right action consumes fill before the next overlapping block.  Use production
reflectors as an oracle, discover exact support bounds from a symbolic mask,
and verify a complete remainder/solve/replay path before writing CUDA.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tarfile
import tempfile

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e995a_packet2_math_bound import operators


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1489_p2_interleaved_similarity.json"
PANEL_LOW = 62
PANEL_HIGH = 64
SPATIAL_BLOCKS = 30
ORACLE_ARCHIVE = ROOT / "archive/e994_candidate_e33fa851_freeze.tar.gz"
ORACLE_SHA = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def oracle_source():
    with tarfile.open(ORACLE_ARCHIVE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("oracle submission missing")
        payload = member.read()
    if hashlib.sha256(payload).hexdigest() != ORACLE_SHA:
        raise RuntimeError("oracle source drift")
    captured = []
    with tempfile.TemporaryDirectory(prefix="e1489_e994_") as directory:
        source_path = Path(directory) / "submission.py"
        source_path.write_bytes(payload)
        spec = importlib.util.spec_from_file_location(
            "e1489_e994_oracle", source_path
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load oracle module")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        class SourceCaptured(Exception):
            pass

        original = module._fast_nvrtc_compile

        def capture(source, name, *args, **kwargs):
            captured.append((source, name))
            raise SourceCaptured

        module._fast_nvrtc_compile = capture
        try:
            module._e549_band32_n1024_cluster4_kernel.__wrapped__()
        except SourceCaptured:
            pass
        finally:
            module._fast_nvrtc_compile = original
            sys.modules.pop(spec.name, None)
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} oracle sources")
    return captured[0]


def compile_main_range(start: int, end: int, name: str):
    # Current split-main has a lower-authoritative checkpoint tied to column
    # 510 and cannot be truncated independently.  Load the exact source-locked
    # complete cluster4 oracle used by E995a from its frozen archive.
    source, old_name = oracle_source()
    loop = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    replacement = (
        f"    for (int output_column = {start}; "
        f"output_column < {end}; ++output_column) {{"
    )
    if (
        source.count(loop) != 1
        or source.count(old_name) != 1
    ):
        raise RuntimeError("main range anchors changed")
    source = source.replace(loop, replacement, 1)
    source = source.replace(old_name, name, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def launch(matrix, kernel, reflectors=None):
    output = matrix.clone()
    if reflectors is None:
        reflectors = torch.zeros(
            (matrix.shape[0], 1024, 32, 64),
            device=matrix.device,
            dtype=torch.float32,
        )
    kernel.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def exact_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    exact = data[
        ~(dense | (repeated & ~(dense | clustered)) | clustered)
    ].contiguous()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(),
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
        cluster_gram=True,
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


def symbolic_bounds(n=1024):
    mask = torch.zeros((n, n), dtype=torch.bool)
    index = torch.arange(n)
    mask[(index[:, None] - index[None, :]).abs() <= 32] = True
    rows = []
    for spatial in range(SPATIAL_BLOCKS - 1, -1, -1):
        start = 63 + spatial * 32
        stop = min(n, start + 33)
        support = torch.arange(start, stop)

        left_columns = torch.where(mask[support].any(dim=0))[0]
        left_low = int(left_columns[0])
        left_high = int(left_columns[-1]) + 1
        # A dense Q_s mixes every active support row, so all those rows gain
        # the union of the pre-action row supports.
        mask[support, left_low:left_high] = True

        right_rows = torch.where(mask[:, support].any(dim=1))[0]
        right_low = int(right_rows[0])
        right_high = int(right_rows[-1]) + 1
        mask[right_low:right_high, support] = True
        rows.append(
            {
                "spatial": spatial,
                "support": [start, stop],
                "left_columns": [left_low, left_high],
                "right_rows": [right_low, right_high],
                "left_width": left_high - left_low,
                "right_width": right_high - right_low,
            }
        )
    return rows, mask


@torch.no_grad()
def interleaved(matrix, op, bounds, bounded: bool):
    output = matrix.clone()
    for row in bounds:
        spatial = row["spatial"]
        start, stop = row["support"]
        width = stop - start
        local = op[:, spatial, :width, :width]
        if bounded:
            left_low, left_high = row["left_columns"]
            right_low, right_high = row["right_rows"]
        else:
            left_low, left_high = 0, output.shape[-1]
            right_low, right_high = 0, output.shape[-1]
        left = output[:, start:stop, left_low:left_high].contiguous()
        output[:, start:stop, left_low:left_high] = local.mT @ left
        right = output[:, right_low:right_high, start:stop].contiguous()
        output[:, right_low:right_high, start:stop] = right @ local
    return output


@torch.no_grad()
def finish(matrix, reflectors, remainder):
    tri, reflectors = launch(matrix, remainder, reflectors)
    vectors, values = sub._e549_tridiag_solve1024(tri)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    for _ in range(2):
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    prefix = compile_main_range(0, PANEL_LOW, "e1489_prefix_0_62")
    panel = compile_main_range(PANEL_LOW, PANEL_HIGH, "e1489_panel_62_64")
    remainder = compile_main_range(PANEL_HIGH, 1022, "e1489_remainder_64_1022")
    band = exact_band()
    checkpoint, reflectors = launch(band, prefix)
    production, production_reflectors = launch(
        checkpoint, panel, reflectors.clone()
    )
    op = operators(production_reflectors)
    bounds, final_mask = symbolic_bounds()
    full = interleaved(checkpoint, op, bounds, False)
    bounded = interleaved(checkpoint, op, bounds, True)

    full_delta = full - production
    bounded_delta = bounded - production
    inter_delta = bounded - full
    output = finish(bounded, production_reflectors, remainder)
    checker = list(check_implementation(band, output))
    result = {
        "experiment": "E1489 p2 interleaved spatial similarities",
        "submission_sha256": EXPECTED,
        "batch": int(band.shape[0]),
        "segment": [PANEL_LOW, PANEL_HIGH],
        "symbolic": {
            "max_left_width": max(row["left_width"] for row in bounds),
            "max_right_width": max(row["right_width"] for row in bounds),
            "mean_left_width": sum(row["left_width"] for row in bounds)
            / len(bounds),
            "mean_right_width": sum(row["right_width"] for row in bounds)
            / len(bounds),
            "final_nonzeros": int(final_mask.sum()),
            "bounds": bounds,
        },
        "full_interleaved_vs_production": {
            "max_abs": float(full_delta.abs().amax()),
            "relative_frobenius": float(
                torch.linalg.vector_norm(full_delta)
                / torch.linalg.vector_norm(production)
            ),
        },
        "bounded_vs_production": {
            "max_abs": float(bounded_delta.abs().amax()),
            "relative_frobenius": float(
                torch.linalg.vector_norm(bounded_delta)
                / torch.linalg.vector_norm(production)
            ),
        },
        "bounded_vs_full_interleaved": {
            "bitwise": bool(torch.equal(bounded, full)),
            "max_abs": float(inter_delta.abs().amax()),
            "relative_frobenius": float(
                torch.linalg.vector_norm(inter_delta)
                / torch.linalg.vector_norm(full)
            ),
        },
        "end_to_end_checker": checker,
        "decision": (
            "BUILD_FUSED_CUDA_PACKET" if checker[0] else "NO_GO_MATH"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
