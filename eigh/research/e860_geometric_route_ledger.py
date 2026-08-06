"""E860 source-locked geometric1024 route/perfect-deletion ledger."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = Path("/tmp/e854_integration/submission.py")
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
OUTPUT = ROOT / "results/e860_geometric_route_ledger_d7692a21.json"
LOG = ROOT / "results/e860_geometric_route_ledger_d7692a21.log"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if digest(SOURCE) != EXPECTED_HASH:
    raise RuntimeError("E860 source lock mismatch")
spec = importlib.util.spec_from_file_location("e860_submission", SOURCE)
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def environment(stage):
    props = torch.cuda.get_device_properties(0)
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch {uuid} {current}/{default}")
    text = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
        "--format=csv,noheader,nounits"], text=True)
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid and int(fields[0]) != os.getpid():
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU1 process: {foreign}")
    return {"stage": stage, "name": props.name, "uuid": uuid,
            "current_stream": current, "default_stream": default,
            "foreign_processes": foreign, "source_hash": digest(SOURCE),
            "active_hash_ignored": digest(ROOT / "submission.py")}


def matrix():
    return generate_input(60, 1024, 0, benchmark_input_seed(780007),
                          "lapack_dense_geometric_spectrum")


NAMES = (
    "_e094_fused_n1024_route", "_lowrank_geometric352_eigh",
    "_e470_geometric_cqr352", "_active352_completion", "_factor_pair",
    "_active352_factor_pair160", "_e209_geometric_magnitude_split_n352",
    "_e202_n352_symmetric_sign", "_e202_n352_symmetric_square",
    "_e202_n352_cqr176", "_e202_n352_child176_eigh",
    "_merge_geometric352_output", "_certify_geometric_output",
)


@torch.no_grad()
def nested(data):
    originals, rows = {}, []
    depth, sequence = {"v": 0}, {"v": 0}
    for name in NAMES:
        original = getattr(sub, name); originals[name] = original
        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
            dep, seq = depth["v"], sequence["v"]
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            sequence["v"] += 1; depth["v"] += 1
            begin.record(); output = __original(*args, **kwargs); end.record()
            depth["v"] -= 1; rows.append((seq, dep, __name, shape, begin, end))
            return output
        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    try:
        begin.record(); output = sub.custom_kernel(data); end.record(); end.synchronize()
    finally:
        for name, original in originals.items(): setattr(sub, name, original)
    return {"total_ms": float(begin.elapsed_time(end)),
            "checker": list(check_implementation(data, output)),
            "calls": [{"sequence": seq, "depth": dep, "name": name, "shape": shape,
                       "milliseconds": float(a.elapsed_time(b))}
                      for seq, dep, name, shape, a, b in sorted(rows)]}


def elapsed(fn):
    clear_l2_cache(); a = torch.cuda.Event(True); b = torch.cuda.Event(True)
    a.record(); out = fn(); b.record(); b.synchronize(); value = float(a.elapsed_time(b)); del out
    return value


def timing(fn, repeats=7):
    for _ in range(2): out = fn(); del out
    torch.cuda.synchronize(); samples = [elapsed(fn) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    torch.cuda.set_device(0); start = environment("start"); data = matrix()
    warm = sub.custom_kernel(data); warm_check = list(check_implementation(data, warm))
    profile = nested(data)
    batch, n, _ = data.shape; rank = 352
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    basis0 = eye[:, :, :rank].clone()
    torch.set_float32_matmul_precision("high"); basis1 = data @ (data @ basis0)
    torch.set_float32_matmul_precision("highest"); basisq = sub._e470_geometric_cqr352(basis1)
    torch.set_float32_matmul_precision("high"); basis2 = data @ (data @ basisq)
    torch.set_float32_matmul_precision("highest"); full = sub._active352_completion(basis2.contiguous())
    basis, complement = full[:, :, :rank], full[:, :, rank:]
    projected = basis.mT @ data @ basis
    rotation, values = sub._e209_geometric_magnitude_split_n352(projected)
    dominant = basis @ rotation
    stages = {}
    torch.set_float32_matmul_precision("high")
    stages["first_a2_range"] = timing(lambda: data @ (data @ basis0), 9)
    stages["first_identity_elided"] = timing(lambda: data @ data[:, :, :rank], 9)
    torch.set_float32_matmul_precision("highest")
    stages["cqr352"] = timing(lambda: sub._e470_geometric_cqr352(basis1), 7)
    torch.set_float32_matmul_precision("high")
    stages["second_a2_range"] = timing(lambda: data @ (data @ basisq), 9)
    stages["second_single_a"] = timing(lambda: data @ basisq, 9)
    torch.set_float32_matmul_precision("highest")
    stages["active352_completion"] = timing(lambda: sub._active352_completion(basis2.contiguous()), 7)
    stages["project352"] = timing(lambda: basis.mT @ data @ basis, 9)
    stages["active352_solver"] = timing(lambda: sub._e209_geometric_magnitude_split_n352(projected), 7)
    stages["dominant_backtransform"] = timing(lambda: basis @ rotation, 9)
    stages["merge"] = timing(lambda: sub._merge_geometric352_output(complement, dominant, values), 9)
    stages["parent"] = timing(lambda: sub.custom_kernel(data), 9)
    totals = defaultdict(float)
    for row in profile["calls"]: totals[f"{row['name']}:{row['shape']}"] += row["milliseconds"]
    result = {"experiment": "E860 geometric route ledger", "measurement_hash": EXPECTED_HASH,
              "environment_start": start, "warm_checker": warm_check, "profile": profile,
              "aggregate_ms": dict(totals), "stages": stages, "gate_ms": 0.30,
              "identity_inner_gemm_perfect_saving_ms": stages["first_a2_range"]["median_ms"] - stages["first_identity_elided"]["median_ms"],
              "second_inner_gemm_perfect_saving_ms": stages["second_a2_range"]["median_ms"] - stages["second_single_a"]["median_ms"],
              "production_modified": False, "environment_finish": environment("finish")}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"profile_total={profile['total_ms']:.6f} checker={profile['checker'][0]}", f"stages={stages}",
             f"identity_saving={result['identity_inner_gemm_perfect_saving_ms']:.6f}", f"second_inner_saving={result['second_inner_gemm_perfect_saving_ms']:.6f}"]
    for row in profile["calls"]: lines.append(f"{'  '*row['depth']}{row['name']} {row['shape']} {row['milliseconds']:.6f}ms")
    LOG.write_text("\n".join(lines)+"\n"); print("\n".join(lines), flush=True)


if __name__ == "__main__": main()
