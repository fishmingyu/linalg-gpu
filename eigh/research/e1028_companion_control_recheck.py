"""Recheck the bitwise compact-WY control CSE on the E1014 baseline."""

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import research.b200_companion_control_split as old
from research.e1022_n96_pdl_pipeline import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1028_companion_control_recheck_78da4b49.json"
ORIGINAL = sub._compact_block_update


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def reduce_dense(dense, enabled):
    sub._compact_block_update = old.candidate_block_update if enabled else ORIGINAL
    try:
        return sub.dense_to_band32(
            dense,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
            cluster_gram=True,
        )
    finally:
        sub._compact_block_update = ORIGINAL


def parent(data, enabled):
    sub._compact_block_update = old.candidate_block_update if enabled else ORIGINAL
    try:
        return sub.custom_kernel(data)
    finally:
        sub._compact_block_update = ORIGINAL


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense_mask = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense_mask | clustered)
    exact = ~(dense_mask | repeated | clustered)
    exact_data = data[exact].contiguous()
    native = sub._e549_native_band32_mask(exact_data)
    dense = exact_data[~native].contiguous()
    reduced0, panels0 = reduce_dense(dense, False)
    reduced1, panels1 = reduce_dense(dense, True)
    bitwise = bool(torch.equal(reduced0, reduced1)) and all(
        a[0] == b[0] and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
        for a, b in zip(panels0, panels1)
    )
    output = parent(data, True)
    report = {
        "experiment": "E1028 compact companion control CSE recheck",
        "submission_sha256": EXPECTED,
        "counts": {
            "exact": int(exact.sum()),
            "native": int(native.sum()),
            "dense": int(dense.shape[0]),
        },
        "bitwise": bitwise,
        "stage": paired(
            lambda: reduce_dense(dense, False),
            lambda: reduce_dense(dense, True),
            24,
        ),
        "parent": paired(
            lambda: parent(data, False), lambda: parent(data, True), 24
        ),
        "checker": list(check_implementation(data, output)),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
