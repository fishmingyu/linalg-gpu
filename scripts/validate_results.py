#!/usr/bin/env python3
"""Validate retained benchmark JSON and recompute geometric means."""

from __future__ import annotations

import argparse
import ast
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
    "eigh-correctness.json": (39, "label"),
    "cholesky-correctness-local.json": (17, "index"),
}
ARTIFACTS = {
    "qr/submission.py": "9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a",
    "eigh/submission.py": "67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603",
    "cholesky/submission.py": "8af90018954e05509b8025d4b1b2e14c1df2620abd576377962adf979cebe45b",
}
MANIFEST_RUNS = {
    "qr": "qr_public",
    "eigh": "eigh_public",
    "cholesky": "cholesky_public_local",
}
ONLINE_LEADERBOARDS = {
    "cholesky": (776, "cholesky", 1, 0.2015311576338281, 923166, 11103, 15),
    "eigh": (775, "eigh", 4, 6.9164725933168174, 877085, 3966, 13),
    "qr": (774, "qr_v2", 4, 1.438939113050809, 845164, 25793, 12),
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


def require_identities(
    path: Path, rows: list[dict], count: int, identity_key: str
) -> None:
    identities = [row.get(identity_key) for row in rows]
    if identity_key == "index":
        expected = list(range(count))
        if identities != expected:
            raise SystemExit(
                f"{path}: expected sequential indices {expected}, found {identities}"
            )
        return

    if any(value is None for value in identities) or len(set(identities)) != count:
        raise SystemExit(f"{path}: labels are missing or not unique")
    mislabeled = []
    for row in rows:
        profile = row.get("profile", row.get("case", "dense"))
        expected = (
            f"b{row.get('batch')}_n{row.get('n')}_cond{row.get('cond')}_"
            f"{profile}_s{row.get('seed')}"
        )
        if row["label"] != expected:
            mislabeled.append(f"{row['label']} (expected {expected})")
    if mislabeled:
        raise SystemExit(f"{path}: mislabeled rows: {', '.join(mislabeled)}")


def load_dict_call_sequence(path: Path, assignment: str) -> list[dict]:
    """Read a top-level ``NAME = [dict(...), ...]`` without importing GPU code."""
    module = ast.parse(path.read_text(), filename=str(path))
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        if assignment not in names:
            continue
        if not isinstance(node.value, ast.List):
            raise SystemExit(f"{path}: {assignment} must be a list")
        rows = []
        for element in node.value.elts:
            if not (
                isinstance(element, ast.Call)
                and isinstance(element.func, ast.Name)
                and element.func.id == "dict"
                and not element.args
            ):
                raise SystemExit(f"{path}: unsupported {assignment} row syntax")
            rows.append(
                {
                    keyword.arg: ast.literal_eval(keyword.value)
                    for keyword in element.keywords
                    if keyword.arg is not None
                }
            )
        return rows
    raise SystemExit(f"{path}: missing {assignment}")


def validate_online_snapshot(directory: Path, manifest: dict) -> None:
    relative_path = manifest.get("online_snapshot")
    expected_relative_path = "results/gb200/gpumode-online-snapshot.json"
    if relative_path != expected_relative_path:
        raise SystemExit(
            f"manifest online_snapshot must be {expected_relative_path}, found {relative_path}"
        )
    path = ROOT / relative_path
    snapshot = json.loads(path.read_text())
    if snapshot.get("schema_version") != 1:
        raise SystemExit(f"{path}: unsupported schema version")
    leaderboards = snapshot.get("leaderboards", {})
    for algorithm, expected in ONLINE_LEADERBOARDS.items():
        (
            problem_id,
            challenge,
            rank,
            score_ms,
            submission_id,
            line_count,
            benchmark_count,
        ) = expected
        row = leaderboards.get(algorithm, {})
        observed = (
            row.get("problem_id"),
            row.get("challenge"),
            row.get("rank"),
            row.get("submission_id"),
            row.get("line_count"),
            row.get("benchmark_count"),
        )
        wanted = (
            problem_id,
            challenge,
            rank,
            submission_id,
            line_count,
            benchmark_count,
        )
        if observed != wanted:
            raise SystemExit(f"{path}: {algorithm} identity {observed} != {wanted}")
        if row.get("account") != "zhongmingee" or row.get("gpu") != "B200":
            raise SystemExit(f"{path}: {algorithm} account/GPU mismatch")
        if not math.isclose(float(row.get("score_ms")), score_ms, rel_tol=1.0e-15):
            raise SystemExit(f"{path}: {algorithm} score mismatch")
        if not math.isclose(
            float(row.get("score_seconds")) * 1000.0,
            float(row.get("score_ms")),
            rel_tol=1.0e-15,
        ):
            raise SystemExit(f"{path}: {algorithm} score units are inconsistent")
        expected_url = f"https://www.gpumode.com/leaderboard/{problem_id}?tab=rankings"
        if row.get("leaderboard_url") != expected_url:
            raise SystemExit(f"{path}: {algorithm} leaderboard URL mismatch")

    official_rows = leaderboards["cholesky"].get("benchmarks", [])
    if len(official_rows) != 15:
        raise SystemExit(f"{path}: expected 15 Cholesky benchmark definitions")
    require_identities(path, official_rows, 15, "index")
    keys = ("batch", "n", "cond", "seed")
    official_cases = [{key: row[key] for key in keys} for row in official_rows]
    harness_cases = load_dict_call_sequence(ROOT / "cholesky/run_official.py", "BENCHMARKS")
    if official_cases != harness_cases:
        raise SystemExit(f"{path}: Cholesky harness cases differ from the online suite")

    retained_rows = load_rows(directory / "cholesky-public-local.json")
    retained_cases = [{key: row[key] for key in keys} for row in retained_rows]
    if official_cases != retained_cases:
        raise SystemExit(f"{path}: retained Cholesky rows differ from the online suite")
    print(
        "PASS: GPU MODE snapshot #1/#4/#4; "
        "Cholesky official cases 0-14 align with harness and retained rows"
    )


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

    if manifest is not None:
        validate_online_snapshot(args.directory, manifest)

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
        require_identities(path, rows, count, identity_key)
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

    for filename, (count, identity_key) in CORRECTNESS_SUITES.items():
        path = args.directory / filename
        rows = load_rows(path)
        require_passing(path, rows, count)
        require_identities(path, rows, count, identity_key)
        print(f"PASS: {filename.removesuffix('.json')} {count}/{count}")


if __name__ == "__main__":
    main()
