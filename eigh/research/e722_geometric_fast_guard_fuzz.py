"""Four-way fuzz of E721 fast sign plus equal-budget three-boundary guard."""

from __future__ import annotations

import argparse, contextlib, hashlib, json
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e721_geometric_fast_sign_guard import FAST_SIGN, CERTIFICATE

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL_SIGN = sub._e202_n352_symmetric_sign
ORIGINAL_CERT = sub._certify_geometric_output
ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 17, 31, 63, 127, 255, 511, 1024,
    4093, 5907, 7919, 16381, 32749, 65535, 65536, 99173, 99991,
    104729, 131071, 262139, 271828, 314159, 424242, 524287,
    999983, 20260703, 123456789, 271828183, 314159265,
    536870909, 987654319, 987654321, 2147483647, 4294967291,
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched():
    sub._e202_n352_symmetric_sign = FAST_SIGN
    sub._certify_geometric_output = CERTIFICATE
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL_SIGN
        sub._certify_geometric_output = ORIGINAL_CERT


def matrix_for(rotation):
    declared = _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    rows = []
    for rotation in ROTATIONS[args.shard :: args.shards]:
        matrix = matrix_for(rotation)
        with patched():
            output = sub.custom_kernel(matrix)
        check = check_implementation(matrix, output)
        finite = bool(
            torch.isfinite(output[0]).all()
            and torch.isfinite(output[1]).all()
        )
        row = {"rotation": rotation, "check": check, "finite": finite}
        rows.append(row); print(row, flush=True)
        del matrix, output
    result = {
        "experiment": "E722 E721 geometric fuzz",
        "source_hash": source_hash(), "shard": args.shard,
        "shards": args.shards, "rows": rows,
    }
    path = ROOT / f"results/e722_geometric_fast_guard_fuzz_shard{args.shard}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
