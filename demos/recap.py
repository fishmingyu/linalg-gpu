#!/usr/bin/env python3
"""Small CPU checks for the mathematical contracts behind QR, eigh and Cholesky."""

from __future__ import annotations

import argparse
from collections.abc import Callable

import numpy as np


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def orthogonality_error(q: np.ndarray) -> float:
    identity = np.eye(q.shape[1], dtype=q.dtype)
    return relative_error(q.T @ q, identity)


def qr_demo(rng: np.random.Generator, size: int) -> dict[str, float]:
    a = rng.normal(size=(size, size))
    q, r = np.linalg.qr(a)
    return {
        "reconstruction ||A - QR|| / ||A||": relative_error(q @ r, a),
        "orthogonality ||Q^TQ - I|| / ||I||": orthogonality_error(q),
        "lower-triangle of R": float(np.linalg.norm(np.tril(r, k=-1))),
    }


def eigh_demo(rng: np.random.Generator, size: int) -> dict[str, float]:
    raw = rng.normal(size=(size, size))
    a = (raw + raw.T) / 2
    values, q = np.linalg.eigh(a)
    return {
        "eigen residual ||AQ - QΛ|| / ||A||": relative_error(a @ q, q * values),
        "orthogonality ||Q^TQ - I|| / ||I||": orthogonality_error(q),
        "eigenvalues ascending violation": float(np.maximum(0, -np.diff(values)).max()),
    }


def cholesky_demo(rng: np.random.Generator, size: int) -> dict[str, float]:
    b = rng.normal(size=(size, size))
    a = b @ b.T + size * np.eye(size)
    lower = np.linalg.cholesky(a)
    return {
        "reconstruction ||A - LL^T|| / ||A||": relative_error(lower @ lower.T, a),
        "upper-triangle of L": float(np.linalg.norm(np.triu(lower, k=1))),
        "smallest diagonal of L": float(np.diag(lower).min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operation", choices=("all", "qr", "eigh", "cholesky"), default="all")
    parser.add_argument("--size", type=int, default=8, help="square matrix size (>= 2)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.size < 2:
        parser.error("--size must be at least 2")

    demos: dict[str, Callable[[np.random.Generator, int], dict[str, float]]] = {
        "qr": qr_demo,
        "eigh": eigh_demo,
        "cholesky": cholesky_demo,
    }
    chosen = demos if args.operation == "all" else {args.operation: demos[args.operation]}
    for name, demo in chosen.items():
        results = demo(np.random.default_rng(args.seed), args.size)
        print(f"{name.upper()} (n={args.size}, seed={args.seed})")
        for label, value in results.items():
            print(f"  {label}: {value:.3e}")


if __name__ == "__main__":
    main()
