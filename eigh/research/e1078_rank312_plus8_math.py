"""E1078: mathematical screen for a rank-312 plus eight-direction repair.

This is deliberately a research-only implementation.  It keeps E1053's
current PDL n312 eigensolver, changes the eight QR padding columns into real
range samples, and optionally diagonalizes a small boundary window.  The
screen answers whether the missing directions can be recovered before any
kernel/fusion work is attempted.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1053_mixed512_rank312_pdl as pdl312
from research import e995c_mixed512_adaptive_rank312 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
RANK = 312


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(candidate):
    original = sub.mixed_dense_fast
    with pdl312.use_owned():
        sub.mixed_dense_fast = candidate
        try:
            yield
        finally:
            sub.mixed_dense_fast = original


def _finalize(vectors: torch.Tensor, values: torch.Tensor):
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 512, -1))
    return vectors, values


@torch.no_grad()
def candidate(data: torch.Tensor, *, hybrid_solver=None, mode: str, boundary: int = 16):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        # The first 312 columns are identical to E1053.  Only the eight
        # padding columns become genuine range samples.
        first = sub.normalize_columns_(data @ data[:, :, :RANK])
        if mode in ("power2", "hybrid_power2"):
            powered = sub.normalize_columns_(data @ first)
            if mode == "power2":
                first = powered
            else:
                trace = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
                frobenius = data.square().sum(dim=(-2, -1)).sqrt().clamp_min_(1.0e-30)
                dense_rows = trace / frobenius < 8.0
                first = torch.where(dense_rows[:, None, None], powered, first)
        dense_rows = None
        if mode == "hybrid8":
            trace = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            frobenius = data.square().sum(dim=(-2, -1)).sqrt().clamp_min_(1.0e-30)
            dense_rows = trace / frobenius < 8.0
            range_padding = sub.normalize_columns_(data @ data[:, :, RANK:320])
            eye_padding = torch.eye(512, device=data.device)[:, RANK:320]
            padding = torch.where(
                dense_rows[:, None, None], range_padding, eye_padding[None, :, :]
            )
        elif mode in ("rayleigh", "power2", "hybrid_power2"):
            padding = torch.eye(512, device=data.device)[:, RANK:320]
            padding = padding.expand(data.shape[0], -1, -1)
        else:
            padding = sub.normalize_columns_(data @ data[:, :, RANK:320])
        packed = torch.cat((first, padding), dim=-1)
        complete = sub.mixed_qr_active(packed.contiguous(), complete=True, module=None)
        top = complete[:, :, :RANK]
        extra = complete[:, :, RANK:320]
        rest = complete[:, :, 320:]

        rotation, top_values = pdl312.owned(top.mT @ data @ top)
        top = top @ rotation

        if mode == "rayleigh":
            # Diagnostic upper-cost option: retain the old padding/complement
            # and improve all omitted eigenvalues independently.
            tail = complete[:, :, RANK:]
            tail_values = (tail * (data @ tail)).sum(dim=1)
            return _finalize(
                torch.cat((top, tail), dim=-1),
                torch.cat((top_values, tail_values), dim=-1),
            )

        if mode in ("power2", "hybrid_power2"):
            return _finalize(
                torch.cat((top, extra, rest), dim=-1),
                torch.cat(
                    (
                        top_values,
                        torch.zeros((data.shape[0], 200), device=data.device),
                    ),
                    dim=-1,
                ),
            )

        if mode in ("split8", "hybrid8"):
            local_vectors, local_values = sub._e945_n8_eigh(extra.mT @ data @ extra)
            if dense_rows is not None:
                eye8 = torch.eye(8, device=data.device)[None, :, :]
                local_vectors = torch.where(
                    dense_rows[:, None, None], local_vectors, eye8
                )
                local_values = torch.where(
                    dense_rows[:, None], local_values, torch.zeros_like(local_values)
                )
            extra = extra @ local_vectors
            return _finalize(
                torch.cat((top, extra, rest), dim=-1),
                torch.cat(
                    (
                        top_values,
                        local_values,
                        torch.zeros((data.shape[0], 192), device=data.device),
                    ),
                    dim=-1,
                ),
            )

        if mode != "window":
            raise ValueError(mode)

        # Couple the eight recovered range directions only to the top
        # eigenvectors nearest zero.  These are the only columns that can
        # exchange with the omitted small-magnitude subspace.
        indices = top_values.abs().topk(boundary, dim=-1, largest=False).indices
        selected = top.gather(2, indices[:, None, :].expand(-1, 512, -1))
        window = torch.cat((selected, extra), dim=-1)
        local_values, local_vectors = torch.linalg.eigh(window.mT @ data @ window)
        window = window @ local_vectors

        top = top.clone()
        top.scatter_(2, indices[:, None, :].expand(-1, 512, -1), window[:, :, :boundary])
        top_values = top_values.clone()
        top_values.scatter_(1, indices, local_values[:, :boundary])
        return _finalize(
            torch.cat((top, window[:, :, boundary:], rest), dim=-1),
            torch.cat(
                (
                    top_values,
                    local_values[:, boundary:],
                    torch.zeros((data.shape[0], 192), device=data.device),
                ),
                dim=-1,
            ),
        )
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def call(data: torch.Tensor, mode: str, boundary: int):
    if mode == "baseline":
        with pdl312.use_owned():
            return route.call(data, True)

    def local(matrix, *, hybrid_solver=None):
        return candidate(matrix, hybrid_solver=hybrid_solver, mode=mode, boundary=boundary)

    with patched(local):
        return sub.custom_kernel(data)


@torch.no_grad()
def scaled_eigen_rows(data: torch.Tensor, output):
    q, values = output
    residual = torch.linalg.matrix_norm(
        data.double() @ q.double() - q.double() * values.double().unsqueeze(-2),
        ord=1,
        dim=(-2, -1),
    )
    scale = torch.linalg.matrix_norm(data.double(), ord=1, dim=(-2, -1))
    scaled = residual / (torch.finfo(torch.float32).eps * 512 * scale.clamp_min(1.0e-30))
    top = scaled.topk(5)
    return {
        "max": float(top.values[0].item()),
        "indices": [int(value) for value in top.indices.cpu().tolist()],
        "top5": [float(value) for value in top.values.cpu().tolist()],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rotation", type=int, default=20260703)
    parser.add_argument("--modes", default="baseline,rayleigh,split8,window")
    parser.add_argument("--boundary", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if source_hash() != EXPECTED:
        raise RuntimeError(f"source drift: {source_hash()}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")

    data = route.mixed(args.rotation)
    rows = {}
    for mode in args.modes.split(","):
        output = call(data, mode, args.boundary)
        torch.cuda.synchronize()
        rows[mode] = {
            "checker": list(check_implementation(data, output)),
            "eigen_rows": scaled_eigen_rows(data, output),
        }
        del output
        print(mode, rows[mode], flush=True)

    result = {
        "experiment": "E1078 rank312 plus eight mathematical screen",
        "submission_sha256": source_hash(),
        "rotation": args.rotation,
        "boundary": args.boundary,
        "rows": rows,
        "submission_modified": False,
    }
    output_path = args.output or ROOT / f"results/e1078_rank312_plus8_r{args.rotation}.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
