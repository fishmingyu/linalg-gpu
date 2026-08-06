"""Homogeneous rankdef512: let the outer certificate own positive repair."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "3404b42f3de90ce2ce672d66647e1fac8c788a4ce9d619b5e3f472982bc3a768"
ORIGINAL_POSITIVE = sub._rankdef_positive384_fast
ORIGINAL_CERTIFICATE = sub._e204_certify_rankdef512_output
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def certificate_mask(data, vectors, values, matrix_scale=None):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        windows = ((1, 4, -5, 6), (7, 16, -5, 6),
                   (5, 8, -5, 6), (13, 16, -5, 6))
        chunks = []
        for numerator, denominator, left, right in windows:
            center = numerator * n // denominator
            chunks.append(torch.arange(
                max(0, center + left), min(n, center + right), device=data.device
            ))
        indices = torch.cat(chunks)
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        probes = sub._rademacher_probes(n, 4, data.device)
        probe_rhs = probes[None].expand(batch, -1, -1)
        scaled_rhs = values[:, :, None] * probe_rhs
        q_products = vectors @ torch.cat((probe_rhs, scaled_rhs), dim=2)
        compressed = q_products[:, :, :4]
        compressed_scaled = q_products[:, :, 4:]
        products = data @ torch.cat((probe_rhs, compressed, selected), dim=2)
        source_probe = products[:, :, :4]
        compressed_residual = products[:, :, 4:8] - compressed_scaled
        residual = products[:, :, 8:] - selected * selected_values[:, None, :]
        if matrix_scale is None:
            matrix_scale = data.abs().sum(dim=1).amax(dim=1)
        matrix_scale = matrix_scale.clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        orthogonality_score = (
            selected.mT @ selected - torch.eye(selected_count, device=data.device)
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        ordering_score = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale[:, 0]
        probe_score = (
            compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
            / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
        )
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 200.0 * float(n) * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * float(n) * eps)
            & (probe_score <= 5.0e-3)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
            & torch.isfinite(probe_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL_POSITIVE).replace(
        "def _rankdef_positive384_fast(",
        "def e706_rankdef_positive384_no_rayleigh(",
        1,
    )
    source = source.replace("leaf_vectors, _ = _e204_rankdef_n96_eigh(leaves)",
                            "leaf_vectors, leaf_values = _e204_rankdef_n96_eigh(leaves)", 1)
    child_anchor = '''    child_window = child_vectors[:, :, 88:104]
    _, child_rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors = child_vectors.clone()
    child_vectors[:, :, 88:104] = child_window @ child_rotation
'''
    child_new = '''    child_values = torch.cat(
        (leaf_values[: 2 * batch], leaf_values[2 * batch :]), dim=1
    )
    child_window = child_vectors[:, :, 88:104]
    child_window_values, child_rotation = torch.linalg.eigh(
        child_window.mT @ children @ child_window
    )
    child_vectors = child_vectors.clone()
    child_vectors[:, :, 88:104] = child_window @ child_rotation
    child_values = child_values.clone()
    child_values[:, 88:104] = child_window_values
'''
    if source.count(child_anchor) != 1:
        raise RuntimeError("child boundary anchor changed")
    source = source.replace(child_anchor, child_new, 1)
    root_anchor = '''    root_window = vectors[:, :, 176:208]
    _, root_rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation
'''
    root_new = '''    values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
    root_window = vectors[:, :, 176:208]
    root_window_values, root_rotation = torch.linalg.eigh(
        root_window.mT @ data @ root_window
    )
    vectors = vectors.clone()
    vectors[:, :, 176:208] = root_window @ root_rotation
    values = values.clone()
    values[:, 176:208] = root_window_values
'''
    if source.count(root_anchor) != 1:
        raise RuntimeError("root boundary anchor changed")
    source = source.replace(root_anchor, root_new, 1)
    rayleigh_begin = source.index("    aq = data @ vectors\n")
    rayleigh_end = source.index("    return vectors, values\n", rayleigh_begin)
    replacement = '''    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
'''
    source = source[:rayleigh_begin] + replacement + source[rayleigh_end:]
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e706_rankdef_positive384_no_rayleigh"]


CANDIDATE = build_candidate()


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@contextlib.contextmanager
def variant(candidate):
    sub._rankdef_positive384_fast = CANDIDATE if candidate else ORIGINAL_POSITIVE
    try:
        yield
    finally:
        sub._rankdef_positive384_fast = ORIGINAL_POSITIVE


@torch.no_grad()
def parent_with_mask(matrix, candidate):
    masks = []

    def certificate(data, vectors, values, matrix_scale=None):
        mask = certificate_mask(data, vectors, values, matrix_scale)
        masks.append(mask.detach().clone())
        return ORIGINAL_CERTIFICATE(data, vectors, values, matrix_scale)

    with variant(candidate):
        sub._e204_certify_rankdef512_output = certificate
        try:
            output = sub.custom_kernel(matrix)
        finally:
            sub._e204_certify_rankdef512_output = ORIGINAL_CERTIFICATE
    if len(masks) != 1:
        raise RuntimeError(f"certificate count {len(masks)}")
    return output, masks[0]


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(matrix, pairs=32):
    old = lambda: parent(matrix, False)
    new = lambda: parent(matrix, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        a.append(row[False]); b.append(row[True]); savings.append(row[False]-row[True])
    return {"production_ms": statistics.median(a),
            "candidate_ms": statistics.median(b),
            "saving_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings), "pairs": pairs,
            "production_samples": a, "candidate_samples": b, "savings": savings}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    checks = []
    actual = None
    all_pass = True
    for rotation in ROTATIONS:
        matrix = matrix_for(rotation)
        if actual is None:
            actual = matrix
        production, production_mask = parent_with_mask(matrix, False)
        candidate, candidate_mask = parent_with_mask(matrix, True)
        check = check_implementation(matrix, candidate)
        row = {"rotation": rotation, "check": check,
               "production_repairs": torch.nonzero(production_mask).flatten().tolist(),
               "candidate_repairs": torch.nonzero(candidate_mask).flatten().tolist()}
        checks.append(row)
        all_pass &= bool(check[0])
        print(row, flush=True)
        del production, candidate
        if not all_pass:
            break
    timing = paired(actual) if all_pass else None
    result = {"experiment": "E706 homogeneous rankdef skip positive Rayleigh/top16",
              "source_hash": source_hash(), "checks": checks, "parent32": timing,
              "decision": "PROMOTE" if timing and timing["saving_ms"] >= 0.5
              and timing["wins"] >= 24 else "NO_GO"}
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e706_rankdef_skip_positive_rayleigh.json").write_text(
        json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
