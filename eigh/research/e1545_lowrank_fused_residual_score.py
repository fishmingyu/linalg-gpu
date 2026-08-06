"""E1545: fuse positive384 Rayleigh diagonal and residual scores.

Builds on E1544's valid residual-score reconstruction, but replaces its three
large pointwise/reduction operations and materialized residual tensor with one
CUDA kernel.  Each lane owns one contiguous column and walks all rows; a warp
therefore issues coalesced Q/AQ loads at every row.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1544_mixed512_lowrank_residual_scores as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ff7382a771ac5cee038d9713a749da3686aadee5e679680510c73177159a5d33"
OUTPUT = ROOT / "results/e1545_lowrank_fused_residual_score.json"
NAME = "e1545_lowrank_residual_score384"


SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2)
void e1545_lowrank_residual_score384(
    const float* __restrict__ vectors,
    const float* __restrict__ products,
    float* __restrict__ values,
    float* __restrict__ scores,
    int batch) {
  constexpr int N = 384;
  const int matrix = (int)blockIdx.x;
  const int column = (int)blockIdx.y * 256 + (int)threadIdx.x;
  if (matrix >= batch || column >= N) return;
  const long long base = (long long)matrix * N * N + column;
  float dot = 0.0f;
  float pnorm = 0.0f;
  float qnorm = 0.0f;
  #pragma unroll 8
  for (int row = 0; row < N; ++row) {
    const float q = vectors[base + (long long)row * N];
    const float p = products[base + (long long)row * N];
    dot = fmaf(q, p, dot);
    pnorm = fmaf(p, p, pnorm);
    qnorm = fmaf(q, q, qnorm);
  }
  const float dot2 = dot * dot;
  values[(long long)matrix * N + column] = dot;
  scores[(long long)matrix * N + column] =
      fmaxf(pnorm + dot2 * (qnorm - 2.0f), 0.0f);
}
'''


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_scores(vectors, products):
    batch = vectors.shape[0]
    values = torch.empty((batch, 384), device=vectors.device)
    scores = torch.empty_like(values)
    kernel().launch(
        (batch, 2, 1),
        (256, 1, 1),
        (vectors, products, values, scores, batch),
    )
    return values, scores


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_vectors, _ = sub._e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192])
    torch.bmm(root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:])
    root_window = vectors[:, :, 176:208]
    rotation, _ = sub._e951_n32_eigh(root_window.mT @ data @ root_window)
    vectors[:, :, 176:208] = root_window @ rotation
    products = data @ vectors
    values, scores = fused_scores(vectors, products)
    indices = scores.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_products = products.gather(2, gather)
    local = selected.mT @ selected_products
    rotation, local_values = sub._e951_n16_eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError(observed)
    base.candidate = candidate
    public = base.mixed()
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159, 42, 123):
        data = public if rotation is None else base.mixed(rotation)
        base_calls, trial_calls = [], []
        production = base.parent(data, False, base_calls)
        trial = base.parent(data, True, trial_calls)
        torch.cuda.synchronize()
        row = {
            "rotation": rotation,
            "production_checker": list(check_implementation(data, production)),
            "candidate_checker": list(check_implementation(data, trial)),
            "production_exact_calls": base_calls,
            "candidate_exact_calls": trial_calls,
            "q_max_abs": float((production[0] - trial[0]).abs().amax()),
            "l_max_abs": float((production[1] - trial[1]).abs().amax()),
        }
        audits.append(row)
        print(row, flush=True)
        if not row["candidate_checker"][0] or base_calls != trial_calls:
            break
    safe = len(audits) == 12 and all(
        row["candidate_checker"][0]
        and row["production_exact_calls"] == row["candidate_exact_calls"]
        for row in audits
    )
    timing = base.paired(public, pairs=48) if safe else None
    result = {
        "experiment": "E1545 fused positive384 residual score",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "parent_timing": timing,
        "decision": "PROMOTION_CANDIDATE" if timing and timing["paired_saving_median_ms"] >= 0.1 and timing["wins"] >= 34 else "NO_GO",
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
