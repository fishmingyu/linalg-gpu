"""E1112: write nearrank recursive GEMMs directly into merged outputs."""

from contextlib import contextmanager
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
EXPECTED = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
OUTPUT = ROOT / "results/e1112_nearrank_direct_merge.json"
ORIGINAL_POSITIVE = sub.nearrank_positive768_candidate
ORIGINAL_QR = sub.nearrank1024_qr_candidate


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def positive_direct(matrix, *, split_fn=None, low_precision_sign=False):
    if split_fn is None:
        split_fn = sub.spectral_split_fast_cholesky
    batch, n, _ = matrix.shape
    rank = n // 2
    basis, children = split_fn(
        matrix,
        range_iterations=10,
        sign_iterations=6,
        reorthogonalize_every=5,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.8086,
        block_inverse_precision="highest",
        low_precision_sign=low_precision_sign,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
        asymmetric_high_iterations=0,
        asymmetric_complete_qr=True,
        asymmetric_skip_final_low_cqr=True,
        lanczos_stats_fn=sub._e1052_fused_nearrank_lanczos3,
    )
    child_batch, child_n, _ = children.shape
    child_rank = child_n // 2
    child_basis, grandchildren = split_fn(
        children,
        range_iterations=20,
        sign_iterations=9,
        reorthogonalize_every=4,
        lanczos_steps=3,
        lanczos_probes=2,
        range_cholesky_passes=1,
        fused_sign_update=True,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        center_mode="trace_fraction",
        center_trace_fraction=0.9465730329220167,
        block_inverse_precision="highest",
        power_range_iteration=True,
        low_precision_sign=low_precision_sign,
        orthogonalize_fn=sub._nearrank_recursive_orthogonalize,
        lanczos_stats_fn=sub._e1052_fused_nearrank_lanczos3,
    )
    grand_vectors, grand_values = sub._e842_direct_n192_eigh(grandchildren)
    child_vectors = torch.empty_like(children)
    torch.bmm(
        child_basis[:, :, :child_rank],
        grand_vectors[:child_batch],
        out=child_vectors[:, :, :child_rank],
    )
    torch.bmm(
        child_basis[:, :, child_rank:],
        grand_vectors[child_batch:],
        out=child_vectors[:, :, child_rank:],
    )
    child_values = torch.cat(
        (grand_values[:child_batch], grand_values[child_batch:]), dim=-1
    )
    vectors = torch.empty_like(matrix)
    torch.bmm(
        basis[:, :, :rank], child_vectors[:batch], out=vectors[:, :, :rank]
    )
    torch.bmm(
        basis[:, :, rank:], child_vectors[batch:], out=vectors[:, :, rank:]
    )
    values = torch.cat((child_values[:batch], child_values[batch:]), dim=-1)
    width = 8
    begin, end = rank - width, rank + width
    window = vectors[:, :, begin:end]
    local_values, rotation = torch.linalg.eigh(window.mT @ matrix @ window)
    vectors = vectors.clone()
    values = values.clone()
    vectors[:, :, begin:end] = window @ rotation
    values[:, begin:end] = local_values
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


@torch.no_grad()
def qr_direct(
    matrix,
    *,
    qr_module=None,
    split_fn=None,
    cholesky_fn=None,
    compact_wy_fn=None,
    low_precision_projector=False,
    low_precision_sign=False,
):
    if cholesky_fn is None:
        cholesky_fn = sub.cholesky_orthonormalize
    if compact_wy_fn is None:
        compact_wy_fn = sub.compact_wy_orthogonalize_1024x384
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    batch, n, _ = matrix.shape
    nullity = n // 4
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    ratio = 10.0 ** (1.0 / (3 * n // 4 - 1))
    trace_constant = 0.1 * (ratio ** (3 * n // 4) - 1.0) / (ratio - 1.0)
    upper = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
    projector = sub._identity_minus_scaled(matrix, upper)
    if low_precision_projector:
        projector = projector.to(torch.float16)
        for _ in range(6):
            projector = torch.bmm(projector, projector)
        projector = projector.to(torch.float32)
    else:
        for _ in range(6):
            projector = projector @ projector
    projector = 0.5 * (projector + projector.mT)
    null = cholesky_fn(projector[:, :, :nullity].clone(), passes=1, ridge=1e-6)
    null = projector @ null
    for _ in range(2):
        gram = null.mT @ null
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        null = null @ gram
    qr_seed = torch.empty((batch, n, 384), device=matrix.device)
    qr_seed[:, :, :nullity] = null
    qr_seed[:, :, nullity:] = eye[:, :, nullity:384]
    full_basis = compact_wy_fn(
        qr_module, qr_seed, complete=True, newton_steps=0, paired_replay=True
    )
    null = full_basis[:, :, :nullity]
    positive = full_basis[:, :, nullity:]
    projected = positive.mT @ matrix @ positive
    rotation, positive_values = positive_direct(
        projected, split_fn=split_fn, low_precision_sign=low_precision_sign
    )
    vectors = torch.empty_like(matrix)
    vectors[:, :, :nullity].copy_(null)
    torch.bmm(positive, rotation, out=vectors[:, :, nullity:])
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values = torch.cat(
        (torch.zeros((batch, nullity), device=matrix.device), positive_values),
        dim=-1,
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@contextmanager
def patched(enabled):
    sub.nearrank_positive768_candidate = positive_direct if enabled else ORIGINAL_POSITIVE
    sub.nearrank1024_qr_candidate = qr_direct if enabled else ORIGINAL_QR
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = ORIGINAL_POSITIVE
        sub.nearrank1024_qr_candidate = ORIGINAL_QR


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    base = parent(data, False)
    trial = parent(data, True)
    checker = list(check_implementation(data, trial))
    equality = {
        "q_equal": bool(torch.equal(base[0], trial[0])),
        "l_equal": bool(torch.equal(base[1], trial[1])),
        "q_max_abs": float((base[0] - trial[0]).abs().amax()),
        "l_max_abs": float((base[1] - trial[1]).abs().amax()),
    }
    for _ in range(3):
        parent(data, False)
        parent(data, True)
    samples = {"base": [], "candidate": []}
    savings = []
    for index in range(24):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            label = "candidate" if enabled else "base"
            row[label] = elapsed(lambda flag=enabled: parent(data, flag))
            samples[label].append(row[label])
        savings.append(row["base"] - row["candidate"])
    result = {
        "experiment": "E1112 nearrank direct recursive merge",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "equality": equality,
        "timing": {
            "base_median_ms": statistics.median(samples["base"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "samples": samples,
        },
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
