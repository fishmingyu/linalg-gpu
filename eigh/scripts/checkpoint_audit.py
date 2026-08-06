"""Verify a checkpoint manifest and run reproducible promotion gates.

The manifest identifies the readable source and generated submission by
content hash.  Gates are run only when those hashes match, and the hashes are
checked again after the gates finish so concurrent edits cannot silently
contaminate the evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "checkpoints" / "e3156-stable-online6960.json"
OFFICIAL_ROTATIONS = (17, 5907, 99173, 20260703)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def readable_source(directory: Path) -> tuple[list[Path], bytes]:
    parts = sorted(directory.glob("*.py"))
    if not parts:
        raise RuntimeError(f"no Python source parts found in {directory}")
    chunks: list[bytes] = []
    for part in parts:
        chunk = part.read_bytes()
        if not chunk.endswith(b"\n"):
            chunk += b"\n"
        chunks.append(chunk)
    return parts, b"".join(chunks)


def current_identity() -> dict[str, Any]:
    source_directory = ROOT / "src" / "submission_parts"
    artifact = ROOT / "submission.py"
    parts, source = readable_source(source_directory)
    return {
        "source": {
            "directory": str(source_directory.relative_to(ROOT)),
            "bytes": len(source),
            "sha256": hashlib.sha256(source).hexdigest(),
            "parts": [
                {
                    "path": str(part.relative_to(ROOT)),
                    "bytes": part.stat().st_size,
                    "sha256": sha256(part),
                }
                for part in parts
            ],
        },
        "artifact": {
            "path": str(artifact.relative_to(ROOT)),
            "bytes": artifact.stat().st_size,
            "sha256": sha256(artifact),
        },
    }


def load_manifest(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def verify(manifest: dict[str, Any]) -> list[str]:
    current = current_identity()
    errors: list[str] = []
    for section in ("source", "artifact"):
        expected = manifest[section]
        actual = current[section]
        for field in ("path" if section == "artifact" else "directory", "bytes", "sha256"):
            if expected[field] != actual[field]:
                errors.append(
                    f"{section}.{field}: expected {expected[field]!r}, "
                    f"found {actual[field]!r}"
                )
    expected_parts = manifest["source"].get("parts", [])
    if expected_parts != current["source"]["parts"]:
        errors.append("source.parts: readable-source file list or content changed")
    maximum = int(manifest["artifact"].get("max_bytes", 1_000_000))
    if current["artifact"]["bytes"] > maximum:
        errors.append(
            f"artifact.bytes: {current['artifact']['bytes']} exceeds {maximum}"
        )
    return errors


def command_specs(
    stage: str, regression_json_out: Path | None = None
) -> list[tuple[str, list[str]]]:
    python = str(ROOT / ".venv" / "bin" / "python")
    commands = [
        ("build_ast", [python, "scripts/build_submission.py", "--check"]),
        ("kernelguard", [python, "scripts/kernelguard_audit.py", "submission.py"]),
        ("pytest", [python, "-m", "pytest", "-q"]),
        (
            "official39",
            [
                python,
                "benchmarks/bench_eigh.py",
                "--suite",
                "official-tests",
                "--mode",
                "test",
            ],
        ),
    ]
    if stage in ("correctness", "regression"):
        rotation_args: list[str] = []
        for rotation in OFFICIAL_ROTATIONS:
            rotation_args.extend(("--global-seed", str(rotation)))
        commands.append(
            (
                "official_rotations_156",
                [
                    python,
                    "scripts/fuzz_official_seeds.py",
                    "--suite",
                    "tests",
                    *rotation_args,
                ],
            )
        )
    if stage == "regression":
        regression_command = [python, "scripts/check_failure_corpus.py"]
        if regression_json_out is not None:
            regression_command.extend(("--json-out", str(regression_json_out)))
        commands.append(
            (
                "historical_failure_corpus",
                regression_command,
            )
        )
    return commands


def run_command(name: str, command: list[str], timeout: float) -> dict[str, Any]:
    started = time.monotonic()
    try:
        process = subprocess.run(
            command,
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        returncode = process.returncode
        output = process.stdout
        timed_out = False
    except subprocess.TimeoutExpired as error:
        returncode = 124
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors="replace")
        output = stdout + stderr
        timed_out = True
    elapsed = time.monotonic() - started
    print(f"[{name}] {'PASS' if returncode == 0 else 'FAIL'} ({elapsed:.2f}s)")
    if output:
        print(output.rstrip())
    return {
        "name": name,
        "command": command,
        "returncode": returncode,
        "timed_out": timed_out,
        "seconds": elapsed,
        "output": output,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--stage",
        choices=("verify", "quick", "correctness", "regression"),
        default="verify",
        help=(
            "quick adds public gates; correctness adds four rotations; "
            "regression also runs the historical failure corpus"
        ),
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--timeout", type=float, default=1200.0)
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    before_errors = verify(manifest)
    if before_errors:
        for error in before_errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 2
    print(
        f"PASS: {manifest['checkpoint_id']} matches "
        f"{manifest['artifact']['sha256']}"
    )
    if args.stage == "verify":
        return 0

    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    regression_json_out = None
    if args.stage == "regression" and args.json_out is not None:
        regression_json_out = args.json_out.resolve().with_name(
            "failure-corpus.json"
        )
    results = [
        run_command(name, command, args.timeout)
        for name, command in command_specs(args.stage, regression_json_out)
    ]
    after_errors = verify(manifest)
    payload = {
        "schema_version": 1,
        "checkpoint_id": manifest["checkpoint_id"],
        "manifest": str(manifest_path.relative_to(ROOT)),
        "artifact_sha256": manifest["artifact"]["sha256"],
        "stage": args.stage,
        "started_utc": started_utc,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
        "post_gate_identity_errors": after_errors,
        "passed": not after_errors and all(row["returncode"] == 0 for row in results),
    }
    if args.json_out is not None:
        write_json(args.json_out.resolve(), payload)
    if after_errors:
        for error in after_errors:
            print(f"FAIL after gates: {error}", file=sys.stderr)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
