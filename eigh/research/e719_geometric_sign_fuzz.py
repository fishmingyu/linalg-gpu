"""Multi-device seed fuzz for the staged geometric matrix-sign candidates."""

from __future__ import annotations

import argparse, contextlib, hashlib, json
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e717_geometric_aggressive_sign import make_sign as constant_sign
from research.e718_geometric_staged_sign import make_sign as staged_sign

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL = sub._e202_n352_symmetric_sign
ROTATIONS = (
    1, 2, 3, 17, 31, 255, 1024, 5907, 7919, 65535, 65536,
    99173, 99991, 104729, 271828, 424242, 20260703, 123456789,
    314159265, 987654321, 4294967291,
)
CONFIGS = (
    ("staged17_a185_g14_p3", staged_sign(1.85, 14, 3)),
    ("constant18_a180", constant_sign(1.80, 18)),
    ("constant19_a170", constant_sign(1.70, 19)),
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched(function):
    sub._e202_n352_symmetric_sign = function
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL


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
    selected = ROTATIONS[args.shard :: args.shards]
    rows = []
    for rotation in selected:
        matrix = matrix_for(rotation)
        checks = {}
        for name, function in CONFIGS:
            with patched(function):
                output = sub.custom_kernel(matrix)
            check = check_implementation(matrix, output)
            finite = bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            )
            checks[name] = {"check": check, "finite": finite}
            print(rotation, name, check, finite, flush=True)
            del output
        rows.append({"rotation": rotation, "checks": checks})
        del matrix
    result = {
        "experiment": "E719 geometric sign fuzz",
        "source_hash": source_hash(), "shard": args.shard,
        "shards": args.shards, "rows": rows,
    }
    path = ROOT / f"results/e719_geometric_sign_fuzz_shard{args.shard}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(path, flush=True)


if __name__ == "__main__":
    main()
