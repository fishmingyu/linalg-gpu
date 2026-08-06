"""Research-only validation of blocked-B4 n128 leaves in LAPACK-even n512.

This monkey-patches ``submission._small_n128_eigh`` only for the duration of
each call.  It deliberately does not modify submission.py.
"""

from __future__ import annotations

import gc
import statistics
import sys

import torch

sys.path.insert(0, "/home/zhongmingy/repos/eigh-submission")

import submission as s
from reference import check_implementation, generate_input
from research.tmp_n128_blocked import candidate, reduce_kernel, solve_kernel


@torch.no_grad()
def main() -> None:
    assert torch.cuda.current_device() == 0, (
        "Run with CUDA_VISIBLE_DEVICES=2 so physical GPU2 is logical cuda:0"
    )
    reduction = reduce_kernel(4)
    solve = solve_kernel(True)

    @torch.no_grad()
    def blocked_leaf(data: torch.Tensor):
        return candidate(data, reduction, solve)

    original_leaf = s._small_n128_eigh

    @torch.no_grad()
    def run(data: torch.Tensor, use_candidate: bool):
        if not use_candidate:
            return s.custom_kernel(data)
        s._small_n128_eigh = blocked_leaf
        try:
            return s.custom_kernel(data)
        finally:
            s._small_n128_eigh = original_leaf

    # Include both public seeds and 20 unrelated random rotations/sign spectra.
    seeds = [920008, 780001] + [101_003 + 7_919 * i for i in range(20)]
    candidate_passes = 0
    baseline_passes = 0
    print("correctness batch=16 case=lapack_dense_even_spectrum")
    for index, seed in enumerate(seeds):
        data = generate_input(16, 512, 0, seed, "lapack_dense_even_spectrum")
        baseline = run(data, False)
        base_good, base_message = check_implementation(data, baseline)
        del baseline
        candidate_output = run(data, True)
        cand_good, cand_message = check_implementation(data, candidate_output)
        del candidate_output, data
        baseline_passes += int(base_good)
        candidate_passes += int(cand_good)
        print(
            f"seed[{index:02d}]={seed} base={base_good} cand={cand_good}\n"
            f"  base: {base_message}\n"
            f"  cand: {cand_message}",
            flush=True,
        )
        gc.collect()
    print(
        f"correctness_summary baseline={baseline_passes}/{len(seeds)} "
        f"candidate={candidate_passes}/{len(seeds)}",
        flush=True,
    )

    # Exact public benchmark shape and seed. Alternate order to suppress drift.
    data = generate_input(640, 512, 0, 780001, "lapack_dense_even_spectrum")
    for use_candidate in (False, True):
        output = run(data, use_candidate)
        torch.cuda.synchronize()
        del output

    samples = {False: [], True: []}
    for repeat in range(12):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        for use_candidate in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = run(data, use_candidate)
            end.record()
            end.synchronize()
            samples[use_candidate].append(begin.elapsed_time(end))
            del output
    base_median = statistics.median(samples[False])
    cand_median = statistics.median(samples[True])
    print(f"official_baseline_samples_ms={samples[False]}")
    print(f"official_candidate_samples_ms={samples[True]}")
    print(
        f"official_paired_median_ms baseline={base_median:.6f} "
        f"candidate={cand_median:.6f} delta={cand_median-base_median:.6f} "
        f"speedup={base_median/cand_median:.6f}x "
        f"saving={(base_median-cand_median)/base_median*100.0:.3f}%"
    )


if __name__ == "__main__":
    main()
