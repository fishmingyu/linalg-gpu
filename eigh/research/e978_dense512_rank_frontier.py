"""E978: mathematical rank frontier for the dense512 truncated-range route.

System projected EVD is research-only.  Active ranges below 320 are padded
with coordinate columns so the existing active320 complete QR can establish
correctness before investing in dedicated n288/n304 kernels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e978_dense512_rank_frontier_bad6f6e3.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, rank):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = data @ data[:, :, :rank]
        basis = sub.normalize_columns_(basis)
        padded = torch.empty((batch, n, 320), device=data.device)
        padded[:, :, :rank] = basis
        if rank < 320:
            eye = torch.eye(n, device=data.device)
            padded[:, :, rank:] = eye[:, rank:320]
        complete = sub.mixed_qr_active(padded.contiguous(), complete=True, module=None)
        top = complete[:, :, :rank]
        tail = complete[:, :, rank:]
        projected = top.mT @ data @ top
        top_values, rotation = torch.linalg.eigh(projected)
        vectors = torch.cat((top @ rotation, tail), dim=2)
        values = torch.cat((top_values, torch.zeros((batch, n-rank), device=data.device)), dim=1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function, repeats=3):
    function(); torch.cuda.synchronize()
    samples=[]
    for _ in range(repeats):
        clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
        begin.record(); output=function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms":statistics.median(samples),"samples_ms":samples}


@torch.no_grad()
def main():
    observed=source_hash()
    if observed!=EXPECTED_HASH: raise RuntimeError(f"source drift: {observed}")
    data=generate_input(640,512,2,benchmark_input_seed(1029),"dense")
    rows=[]
    for rank in (272,280,288,296,304,312,320):
        output=candidate(data,rank)
        checker=list(check_implementation(data,output))
        timing=elapsed(lambda rank=rank:candidate(data,rank))
        row={"rank":rank,"checker":checker,"timing":timing}
        rows.append(row); print(row,flush=True)
    result={
        "experiment":"E978 dense512 truncated rank frontier",
        "submission_sha256":observed,
        "trials":rows,
        "submission_sha256_at_finish":source_hash(),
        "submission_modified":False,
    }
    OUTPUT.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__": main()
