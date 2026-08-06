"""Parent32: current skip-first finite guard versus full safe E083 split."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
import research.bw497_dense512_pivot_guard_audit as audit
from research.benchmark_inputs import benchmark_input_seed
from reference import generate_input


EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
RESULT_PATH = ROOT / "results/bw500_dense512_current_skip_guard_parent.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def foreign_processes(uuid):
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("default stream required")
    props = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(props.uuid))
    if outsiders:
        raise RuntimeError(f"foreign processes: {outsiders}")

    data = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    projected = audit.capture_projected(data)
    stage24 = audit.paired(
        lambda: audit.safe(projected),
        lambda: audit.CURRENT(projected),
        24,
        labels=("safe", "current"),
    )
    parent32 = audit.paired(
        lambda: audit.parent(data, audit.safe),
        lambda: audit.parent(data, audit.CURRENT),
        32,
        labels=("safe", "current"),
    )
    result = {
        "experiment": "BW500_dense512_current_skip_guard_parent",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "stage24_safe_vs_current": stage24,
        "parent32_safe_vs_current": parent32,
        "target_parent_saving_ms": 0.5,
        "target_met": parent32["paired_saving_median_ms"] >= 0.5,
        "correctness_source": (
            "results/bw497_dense512_pivot_guard_audit.json: current actual "
            "and rotations 17/5907/99173/20260703 all pass"
        ),
        "auxiliary_streams": False,
    }
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift at finish: {source_hash()}")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
