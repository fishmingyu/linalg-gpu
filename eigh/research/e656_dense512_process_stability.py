"""Eight fresh-process dense512 stability gate for frozen f00baf90 source."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
PHYSICAL_GPU = 0
GPU_UUID = "GPU-1a3926c2-7fb0-74c6-559b-f515e8514813"
RUNS = 8


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def gpu_pids() -> list[int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader",
        ],
        text=True,
    )
    result = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 2 and fields[0] == GPU_UUID:
            result.append(int(fields[1]))
    return result


def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise SystemExit(f"pre-gate source drift: {source_hash()}")
    output = ROOT / "results/e656_dense512_stability_f00baf90.json"
    rows = []
    if output.exists():
        previous = json.loads(output.read_text())
        if previous.get("decision") == "NONFINITE_REPRODUCED":
            raise SystemExit("refusing to resume after a non-finite reproduction")
        rows = [row for row in previous.get("rows", []) if row["status"] == "pass"]
        for row in rows:
            row.setdefault("physical_gpu", previous.get("physical_gpu", 2))
            row.setdefault("gpu_uuid", previous.get("gpu_uuid"))
        print(f"resuming_after_valid_passes={len(rows)}", flush=True)
    decision = "PASS_8_OF_8"
    for index in range(len(rows) + 1, RUNS + 1):
        before = source_hash()
        foreign_before = gpu_pids()
        if before != EXPECTED_HASH or foreign_before:
            decision = "ABORT_ENVIRONMENT"
            rows.append(
                {
                    "run": index,
                    "status": "environment_abort",
                    "source_hash": before,
                    "foreign_pids": foreign_before,
                    "physical_gpu": PHYSICAL_GPU,
                    "gpu_uuid": GPU_UUID,
                }
            )
            print(
                f"run={index} environment_abort hash={before} "
                f"foreign={foreign_before}",
                flush=True,
            )
            break

        json_path = ROOT / f"results/e656_dense512_stability_run{index}_f00baf90.json"
        log_path = ROOT / f"results/e656_dense512_stability_run{index}_f00baf90.log"
        json_path.unlink(missing_ok=True)
        started = time.monotonic()
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = str(PHYSICAL_GPU)
        environment["PYTHONPATH"] = "."
        command = [
            str(ROOT / ".venv/bin/python"),
            "benchmarks/bench_eigh.py",
            "--case",
            "640,512,2,dense,1029",
            "--leaderboard-prewarm",
            "--json-out",
            str(json_path.relative_to(ROOT)),
        ]
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            interruption = None
            while process.poll() is None:
                observed = source_hash()
                if observed != EXPECTED_HASH:
                    interruption = f"source_drift:{observed}"
                    process.kill()
                    break
                foreign = [pid for pid in gpu_pids() if pid != process.pid]
                if foreign:
                    interruption = f"foreign_gpu{PHYSICAL_GPU}_pids:{foreign}"
                    process.kill()
                    break
                time.sleep(0.2)
            returncode = process.wait()
        wall_seconds = time.monotonic() - started
        after = source_hash()
        text = log_path.read_text(errors="replace")
        nonfinite = "NaN or Inf" in text or "non-finite" in text.lower()
        row = {
            "run": index,
            "status": "pass" if returncode == 0 and interruption is None else "fail",
            "returncode": returncode,
            "wall_seconds": wall_seconds,
            "nonfinite": nonfinite,
            "interruption": interruption,
            "source_hash_before": before,
            "source_hash_after": after,
            "physical_gpu": PHYSICAL_GPU,
            "gpu_uuid": GPU_UUID,
            "json": str(json_path.relative_to(ROOT)),
            "log": str(log_path.relative_to(ROOT)),
        }
        if returncode == 0 and interruption is None and json_path.exists():
            payload = json.loads(json_path.read_text())
            if len(payload) != 1 or payload[0].get("status") != "pass":
                row["status"] = "fail"
            else:
                row["mean_ms"] = payload[0]["mean_ms"]
                row["best_ms"] = payload[0]["best_ms"]
                row["benchmark_runs"] = payload[0]["runs"]
        rows.append(row)
        print(
            f"run={index} status={row['status']} nonfinite={nonfinite} "
            f"wall={wall_seconds:.3f}s mean_ms={row.get('mean_ms')} "
            f"hash={after}",
            flush=True,
        )
        if after != EXPECTED_HASH:
            decision = "ABORT_SOURCE_DRIFT"
            break
        if interruption is not None:
            decision = "ABORT_ENVIRONMENT"
            break
        if row["status"] != "pass":
            decision = "NONFINITE_REPRODUCED" if nonfinite else "PROCESS_FAILURE"
            break

    passed = sum(row["status"] == "pass" for row in rows)
    result = {
        "experiment": "dense512 fresh-process stability gate",
        "submission_sha256": EXPECTED_HASH,
        "physical_gpus": sorted({row["physical_gpu"] for row in rows}),
        "gpu_uuids": sorted({row["gpu_uuid"] for row in rows}),
        "requested_runs": RUNS,
        "completed_runs": len(rows),
        "passed_runs": passed,
        "nonfinite_failures": sum(bool(row.get("nonfinite")) for row in rows),
        "decision": decision if passed != RUNS else "PASS_8_OF_8",
        "rows": rows,
        "submission_sha256_at_finish": source_hash(),
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "passed_runs": passed,
        "nonfinite_failures": result["nonfinite_failures"],
    }, indent=2), flush=True)
    if result["decision"] != "PASS_8_OF_8":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
