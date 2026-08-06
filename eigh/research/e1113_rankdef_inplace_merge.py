"""E1113: remove owned rankdef clones and write the final merge directly."""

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
EXPECTED = "2d764d800d034dc304bd81f508faf5601ed9848a6f46aa2df5961499ebaaa789"
OUTPUT = ROOT / "results/e1113_rankdef_inplace_merge.json"
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast
ORIGINAL_PARENT = sub._rankdef_eigh_512_guarded


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def positive_inplace(data):
    batch = data.shape[0]
    root_basis, children = sub._rankdef_positive384_root_split_one_sided(data)
    child_basis, leaves = sub._rankdef_positive192_child_split_one_sided(children)
    leaf_vectors, _ = sub._e204_rankdef_n96_eigh(leaves)
    child_vectors = torch.empty_like(child_basis)
    torch.bmm(
        child_basis[:, :, :96],
        leaf_vectors[: 2 * batch],
        out=child_vectors[:, :, :96],
    )
    torch.bmm(
        child_basis[:, :, 96:],
        leaf_vectors[2 * batch :],
        out=child_vectors[:, :, 96:],
    )
    child_window = child_vectors[:, :, 88:104]
    child_rotation, _ = sub._e951_n16_eigh(
        child_window.mT @ children @ child_window
    )
    child_repaired = child_window @ child_rotation
    child_vectors[:, :, 88:104] = child_repaired
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = torch.empty_like(root_basis)
    torch.bmm(
        root_basis[:, :, :192],
        child_vectors[:batch],
        out=vectors[:, :, :192],
    )
    torch.bmm(
        root_basis[:, :, 192:],
        child_vectors[batch:],
        out=vectors[:, :, 192:],
    )
    root_window = vectors[:, :, 176:208]
    root_rotation, _ = sub._e951_n32_eigh(root_window.mT @ data @ root_window)
    root_repaired = root_window @ root_rotation
    vectors[:, :, 176:208] = root_repaired
    torch.set_float32_matmul_precision(previous)
    aq = data @ vectors
    values, residual_energy = sub._rankdef_positive384_residual_stats(vectors, aq)
    indices = residual_energy.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_products = aq.gather(2, gather)
    local = selected.mT @ selected_products
    local = 0.5 * (local + local.mT)
    rotation, local_values = sub._e951_n16_eigh(local)
    repaired = selected @ rotation
    vectors.scatter_(2, gather, repaired)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


def parent_direct(data):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        ratio = 10.0 ** (1.0 / 383.0)
        trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
        projector = sub._identity_minus_scaled(data, upper)
        for _ in range(5):
            projector = projector @ projector
        projector = 0.5 * (projector + projector.mT)
        null = sub._rankdef_cqr128(
            projector[:, :, :128].clone(), ridge=1.0e-6, gram_precision="high"
        )
        null = sub.normalize_columns_(projector @ null)
        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = sub.normalize_columns_(null)
            else:
                null = sub._e989_rankdef_cqr128_inverse(
                    null, ridge=1.0e-7, gram_precision="high"
                )
        positive = sub._rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = positive_inplace(projected)
        vectors = torch.empty_like(data)
        vectors[:, :, :128].copy_(null)
        torch.bmm(positive, rotation, out=vectors[:, :, 128:])
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (
                torch.zeros((batch, 128), device=data.device, dtype=data.dtype),
                positive_values,
            ),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub._rankdef_positive384_fast = positive_inplace if enabled else ORIGINAL_POSITIVE
    sub._rankdef_eigh_512_guarded = parent_direct if enabled else ORIGINAL_PARENT
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE
        sub._rankdef_eigh_512_guarded = ORIGINAL_PARENT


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
    data = generate_input(640, 512, 0, benchmark_input_seed(770003), "rankdef")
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
        "experiment": "E1113 rankdef in-place recursive merge",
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
