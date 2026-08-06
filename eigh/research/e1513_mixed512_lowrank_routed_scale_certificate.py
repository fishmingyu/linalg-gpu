"""E1513: reuse routed matrix L1 scale in the mixed512 lowrank certificate.

E153 routing already computes the maximum row L1 norm.  Since inputs are
symmetric, this is the certificate's matrix L1 norm.  Supply it to E668 and
launch partial reductions only for the 88 selected columns instead of all
512 columns.  All selected A@Q/Gram work, thresholds, host decision, and exact
fallback remain unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1513_mixed512_lowrank_routed_scale_certificate.json"
ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_SCHEDULED = sub._mixed512_eigh_scheduled
WINDOWS = (
    (1, 4, -8, 8),
    (7, 16, -4, 4),
    (5, 8, -8, 8),
    (13, 16, -4, 4),
    (1, 1, -40, 0),
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def certify_supplied(data, vectors, values, matrix_scale):
    batch = data.shape[0]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        chunks = []
        for numerator, denominator, left, right in WINDOWS:
            center = numerator * 512 // denominator
            chunks.append(torch.arange(
                max(0, center + left), min(512, center + right), device=data.device
            ))
        indices = torch.cat(chunks)
        selected_vectors = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4, 512), device=data.device, dtype=torch.float32)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        scores = torch.empty((batch, 4), device=data.device, dtype=torch.float32)
        sub._e668_certificate_partial_reduction_kernel[(batch, 11)](
            data,
            selected_vectors,
            selected_values,
            products,
            gram,
            values,
            workspace,
            selected_count=88,
            n=512,
            block_cols=8,
            supplied_scale=True,
            num_warps=8,
            num_stages=1,
        )
        # A slightly smaller supplied scale is one-sided conservative relative
        # to production if the row/column reduction orders differ by roundoff.
        conservative_scale = matrix_scale * 0.999
        eps = torch.finfo(torch.float32).eps
        sub._e668_certificate_final_reduction_kernel[(batch,)](
            workspace,
            values,
            conservative_scale,
            safe,
            scores,
            matrix_scale_stride=conservative_scale.stride(0),
            supplied_scale=True,
            selected_count=88,
            eigen_limit=0.90 * 200.0 * 512.0 * eps,
            ordering_limit=0.975 * 100.0 * 512.0 * eps,
            n=512,
            num_warps=8,
            num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


def build_lowrank():
    source = inspect.getsource(ORIGINAL_LOW).replace(
        "def _e212_mixed_lowrank512 (data :torch .Tensor )->output_t :",
        "def e1513_lowrank (data :torch .Tensor ,matrix_scale :torch .Tensor )->output_t :",
        1,
    )
    begin = source.index("        return _certify_eigh_output (")
    end = source.index("\n    finally :", begin)
    source = source[:begin] + "        return _e1513_certify_supplied (data ,vectors ,values ,matrix_scale )" + source[end:]
    namespace = dict(sub.__dict__)
    namespace["_e1513_certify_supplied"] = certify_supplied
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1513_lowrank"]


CANDIDATE_LOW = build_lowrank()


def build_scheduled():
    source = inspect.getsource(ORIGINAL_SCHEDULED).replace(
        "def _mixed512_eigh_scheduled (", "def e1513_mixed512_eigh_scheduled (", 1
    )
    old = "    packed =data .index_select (0 ,order )\n"
    new = old + "    packed_scale =stats .index_select (0 ,order )[:,4 ]\n"
    call = "        lowrank_output =_e212_mixed_lowrank512 (lowrank_input )\n"
    replacement = "        lowrank_output =_e1513_lowrank (lowrank_input ,packed_scale [:counts [0 ]])\n"
    if source.count(old) != 1 or source.count(call) != 1:
        raise RuntimeError("scheduled anchors changed")
    namespace = dict(sub.__dict__)
    namespace["_e1513_lowrank"] = CANDIDATE_LOW
    exec(compile(source.replace(old, new, 1).replace(call, replacement, 1), __file__, "exec"), namespace)
    return namespace["e1513_mixed512_eigh_scheduled"]


CANDIDATE_SCHEDULED = build_scheduled()


@contextmanager
def configured(enabled: bool):
    sub._mixed512_eigh_scheduled = CANDIDATE_SCHEDULED if enabled else ORIGINAL_SCHEDULED
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL_SCHEDULED


@torch.no_grad()
def parent(data, enabled: bool):
    with configured(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def route_and_scale(data):
    stats = sub._e153_fused_n512_stats(data)
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats, route_ids, counts,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    count = int(counts[0].item())
    return (
        data.index_select(0, order[:count]).contiguous(),
        stats.index_select(0, order[:count])[:, 4].contiguous(),
    )


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def equality(old, new):
    return {
        "q": bool(torch.equal(old[0], new[0])),
        "l": bool(torch.equal(old[1], new[1])),
        "q_max_abs": float((old[0] - new[0]).abs().amax()),
        "l_max_abs": float((old[1] - new[1]).abs().amax()),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = mixed()
    route, scale = route_and_scale(data)
    old = ORIGINAL_LOW(route)
    new = CANDIDATE_LOW(route, scale)
    stage = {
        "shape": list(route.shape),
        "equality": equality(old, new),
        "checker": list(check_implementation(route, new)),
    }
    if stage["checker"][0]:
        stage["timing"] = paired(
            lambda: ORIGINAL_LOW(route), lambda: CANDIDATE_LOW(route, scale), 24
        )
    print("stage", json.dumps(stage, indent=2), flush=True)

    checks = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 65536):
        matrix = data if rotation is None else mixed(rotation)
        production = parent(matrix, False)
        candidate = parent(matrix, True)
        row = {
            "rotation": rotation,
            "equality": equality(production, candidate),
            "checker": list(check_implementation(matrix, candidate)),
        }
        checks.append(row)
        print("check", rotation, json.dumps(row, indent=2), flush=True)

    parent_timing = None
    if all(row["checker"][0] and row["equality"]["q"] and row["equality"]["l"] for row in checks):
        parent_timing = paired(lambda: parent(data, False), lambda: parent(data, True), 32)
        print("parent", json.dumps(parent_timing, indent=2), flush=True)
    result = {
        "experiment": "E1513 mixed512 lowrank routed-scale certificate",
        "submission_sha256": EXPECTED,
        "stage": stage,
        "checks": checks,
        "parent_timing": parent_timing,
        "decision": "PROMOTE" if (
            parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.10
            and parent_timing["wins"] >= 24
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
