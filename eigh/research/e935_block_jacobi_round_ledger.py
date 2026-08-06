"""E935: component ledger for one exact31 b64 block-Jacobi round."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e934_mixed1024_block_jacobi_math as jacobi


EXPECTED_HASH = "9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7"
OUTPUT = ROOT / "results/e935_block_jacobi_round_ledger_9f91a3ee.json"


def measure(function, repeats=16):
    for _ in range(3):
        value = function(); del value
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
        begin.record(); value = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del value
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[jacobi.route_masks(data)[3]].contiguous()
    batch, n, _ = exact.shape
    block = 64
    pairs = jacobi.schedule(n // block)[0]
    indices = jacobi.paired_indices(pairs, block, exact.device)
    pair_count = len(pairs)
    width = 2 * block
    vectors = torch.eye(n, device=exact.device).expand(batch, -1, -1).clone()

    def extract():
        return exact[:, indices[:, :, None], indices[:, None, :]].reshape(
            batch * pair_count, width, width
        )

    local = extract()

    def local_evd():
        values, rotation = torch.linalg.eigh(local)
        left_energy = rotation[:, :block, :].square().sum(dim=1)
        left = left_energy.topk(block, dim=1).indices
        right = left_energy.topk(block, dim=1, largest=False).indices
        order = torch.cat((left, right), dim=1)
        rotation = rotation.gather(
            2, order[:, None, :].expand(-1, width, -1)
        )
        return values, rotation.reshape(batch, pair_count, width, width)

    _, rotation = local_evd()
    first = jacobi.apply_columns(exact, rotation, indices)

    ledger = {
        "extract_local128": measure(extract),
        "local128_evd_and_assignment": measure(local_evd),
        "apply_A_columns": measure(
            lambda: jacobi.apply_columns(exact, rotation, indices)
        ),
        "apply_A_rows": measure(
            lambda: jacobi.apply_columns(first.mT, rotation, indices).mT
        ),
        "apply_Q_columns": measure(
            lambda: jacobi.apply_columns(vectors, rotation, indices)
        ),
    }
    ledger["component_sum_ms"] = sum(
        row["median_ms"] for row in ledger.values() if isinstance(row, dict)
    )
    full = measure(lambda: jacobi.one_sweep(exact, vectors, block), repeats=8)
    result = {
        "experiment": "E935 b64 block-Jacobi one-sweep component ledger",
        "submission_sha256": digest,
        "shape": list(exact.shape),
        "local_batch": batch * pair_count,
        "rounds_per_sweep": n // block - 1,
        "ledger_one_round": ledger,
        "full_sweep": full,
        "five_sweep_measured_projection_ms": 5.0 * full["median_ms"],
        "target_complete_solver_ms": 20.0,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
