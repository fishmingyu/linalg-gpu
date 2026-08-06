"""E989A phase profile for warp-prefix Sturm and Householder replay."""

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
import research.e989a_n32_split_parallel_tri as split


OUTPUT = ROOT / "results/e989a_n32_tri_phase_profile_bad6f6e3.json"


def values_source(steps: int):
    source = split.SOLVE_SOURCE
    source = source.replace("KERNEL_NAME", f"e989a_n32_values_s{steps}")
    source = source.replace("NSTEPS", str(steps)).replace("PREFIX_STURM", "1")
    source = source.replace(
        """    if (lane == 0) {
      eigenvalues[eigen] = eigenvalue;""",
        """#if VALUES_ONLY
    if (lane == 0)
      values[(long long)matrix * N + eigen] = eigenvalue;
#else
    if (lane == 0) {
      eigenvalues[eigen] = eigenvalue;""",
    )
    source = source.replace(
        """    z[lane * P + eigen] = x * inverse;
  }
  __syncthreads();""",
        """    z[lane * P + eigen] = x * inverse;
#endif
  }
#if VALUES_ONLY
  return;
#endif
  __syncthreads();""",
    )
    return "#define VALUES_ONLY 1\n" + source


BACKTRANSFORM_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ __launch_bounds__(512, 1)
void e989a_n32_backtransform_only(
    const float* __restrict__ workspace,
    const float* __restrict__ trivec,
    float* __restrict__ vectors,
    int batch) {
  constexpr int N = 32, NN = 1024, WORK = NN + 3 * N;
  const int matrix = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  if (matrix >= batch) return;
  __shared__ float reflectors[NN], tau[N];
  const float* source = workspace + (long long)matrix * WORK;
  for (int index = tid; index < NN; index += 512)
    reflectors[index] = source[index];
  if (tid < N) tau[tid] = source[NN + tid];
  __syncthreads();
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    const int eigen = warp + 16 * pass;
    float x = trivec[(long long)matrix * NN + lane * N + eigen];
    #pragma unroll
    for (int k = N - 2; k >= 0; --k) {
      const float vk = lane > k ? reflectors[lane * N + k] : 0.0f;
      float dot = vk * x;
      #pragma unroll
      for (int shift = 16; shift > 0; shift >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, shift);
      dot = __shfl_sync(0xffffffff, dot, 0);
      if (lane > k) x = fmaf(-tau[k] * dot, vk, x);
    }
    vectors[(long long)matrix * NN + lane * N + eigen] = x;
  }
}
'''


def make(name, source):
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def timing(function, repetitions=1000):
    for _ in range(10):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(9):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(repetitions):
            function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)) / repetitions)
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != split.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    reduce_kernel = split.make_reduce()
    dense = generate_input(20, 32, 1, 42, "dense")
    workspace = split.reduce(reduce_kernel, dense)
    q = torch.empty_like(dense)
    l = torch.empty(dense.shape[:-1], device=dense.device)
    trivec = torch.eye(32, device=dense.device).expand(20, -1, -1).contiguous()
    values = {}
    for steps in (18, 20, 22):
        name = f"e989a_n32_values_s{steps}"
        kernel = make(name, values_source(steps))
        values[str(steps)] = timing(
            lambda k=kernel: k.launch(
                (20, 1, 1),
                (512, 1, 1),
                (workspace, q, l, 20),
            )
        )
    bt_name = "e989a_n32_backtransform_only"
    bt = make(bt_name, BACKTRANSFORM_SOURCE)
    backtransform = timing(
        lambda: bt.launch(
            (20, 1, 1),
            (512, 1, 1),
            (workspace, trivec, q, 20),
        )
    )
    result = {
        "experiment": "E989A n32 tridiagonal phase profile",
        "submission_sha256": digest,
        "prefix_values_only": values,
        "warp_backtransform_only": backtransform,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
