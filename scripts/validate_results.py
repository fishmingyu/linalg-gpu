#!/usr/bin/env python3
"""Validate retained benchmark JSON and recompute geometric means."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_SUITES = {
    "qr": ("qr-public.json", 12, "label"),
    "eigh": ("eigh-public.json", 13, "label"),
    "cholesky": ("cholesky-public-local.json", 15, "index"),
}
CORRECTNESS_SUITES = {
    "eigh-correctness.json": 39,
    "cholesky-correctness-local.json": 17,
}
ARTIFACTS = {
    "qr/submission.py": "9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a",
    "eigh/submission.py": "67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603",
    "cholesky/submission.py": "59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560",
}
MANIFEST_RUNS = {
    "qr": "qr_public",
    "eigh": "eigh_public",
    "cholesky": "cholesky_public_local",
}


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise SystemExit(f"{path}: expected a JSON array")
    return rows


def require_passing(path: Path, rows: list[dict], count: int) -> None:
    if len(rows) != count:
        raise SystemExit(f"{path}: expected {count} rows, found {len(rows)}")
    bad = [
        str(row.get("label", row.get("index", "<unknown>")))
        for row in rows
        if row.get("status") != "pass" or row.get("correctness") is not True
    ]
    if bad:
        raise SystemExit(f"{path}: failed rows: {', '.join(bad)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "directory", type=Path, nargs="?", default=ROOT / "results/gb200"
    )
    args = parser.parse_args()
    retained_directory = (ROOT / "results/gb200").resolve()
    validate_manifest = args.directory.resolve() == retained_directory
    manifest = (
        json.loads((retained_directory / "manifest.json").read_text())
        if validate_manifest
        else None
    )

    for name, expected_sha in ARTIFACTS.items():
        path = ROOT / name
        with path.open("rb") as stream:
            actual_sha = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual_sha != expected_sha:
            raise SystemExit(f"{path}: artifact hash mismatch: {actual_sha}")
    print(f"PASS: {len(ARTIFACTS)} production artifact hashes")

    for algorithm, (filename, count, identity_key) in PUBLIC_SUITES.items():
        path = args.directory / filename
        rows = load_rows(path)
        require_passing(path, rows, count)
        identities = [row.get(identity_key) for row in rows]
        if any(value is None for value in identities) or len(set(identities)) != count:
            raise SystemExit(f"{path}: {identity_key} values are missing or not unique")
        geomean = math.exp(
            sum(math.log(float(row["mean_ms"])) for row in rows) / count
        )
        if manifest is not None:
            recorded = float(
                manifest["runs"][MANIFEST_RUNS[algorithm]]["mean_geomean_ms"]
            )
            if not math.isclose(geomean, recorded, rel_tol=1.0e-12):
                raise SystemExit(
                    f"{path}: manifest geomean {recorded} does not match {geomean}"
                )
        suffix = " (local evaluator-compatible)" if algorithm == "cholesky" else ""
        print(
            f"PASS: {algorithm} {count}/{count}; mean geomean={geomean:.4f} ms{suffix}"
        )

    for filename, count in CORRECTNESS_SUITES.items():
        path = args.directory / filename
        rows = load_rows(path)
        require_passing(path, rows, count)
        print(f"PASS: {filename.removesuffix('.json')} {count}/{count}")


if __name__ == "__main__":
    main()
