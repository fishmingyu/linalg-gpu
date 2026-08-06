"""Phase timing and correctness for the research exact1024 candidate."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import prototype_exact1024 as candidate
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


@torch.no_grad()
def run_phases(
    data: torch.Tensor,
    *,
    cluster8: bool = False,
    back_cols: int = 4,
):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    events[0].record()
    band, panels = sub.dense_to_band32(
        data, precision="tf32x3", save_panels=True
    )
    events[1].record()
    if cluster8:
        tridiagonal, reflectors = candidate.band32_to_tridiagonal_cluster8(band)
    else:
        tridiagonal, reflectors = candidate.band32_to_tridiagonal(band)
    events[2].record()
    vectors, values = candidate.tridiag_twisted(tridiagonal)
    events[3].record()
    if back_cols == 0:
        vectors = candidate.band32_backtransform_compact_wy_from_reflectors(
            vectors, reflectors, use_tf32x3=True
        )
    elif back_cols == -1:
        vectors = candidate.band32_backtransform_compact_wy_from_reflectors(
            vectors, reflectors, use_tf32x3=False
        )
    elif back_cols == 4:
        vectors = candidate.band32_backtransform(vectors, reflectors)
    else:
        vectors = candidate.band32_backtransform_tiled(
            vectors, reflectors, cols=back_cols
        )
    events[4].record()
    vectors = sub.dense_panel_backtransform_fused(vectors, panels)
    events[5].record()
    events[-1].synchronize()
    names = (
        "dense_to_band",
        "band_to_tridiagonal",
        "tridiagonal_eigensolve",
        "band_backtransform",
        "dense_panel_replay",
    )
    phases = {
        name: events[index].elapsed_time(events[index + 1])
        for index, name in enumerate(names)
    }
    return (vectors, values), phases


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cluster8", action="store_true")
    parser.add_argument("--back-cols", type=int, default=4)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")

    # Compile and populate allocator caches outside the measured samples.
    output, _ = run_phases(
        data, cluster8=args.cluster8, back_cols=args.back_cols
    )
    del output
    torch.cuda.synchronize()

    samples = []
    phase_samples = []
    final_output = None
    for _ in range(args.repeats):
        clear_l2_cache()
        output, phases = run_phases(
            data, cluster8=args.cluster8, back_cols=args.back_cols
        )
        samples.append(sum(phases.values()))
        phase_samples.append(phases)
        final_output = output

    assert final_output is not None
    good, message = check_implementation(data, final_output)
    medians = {
        name: statistics.median(sample[name] for sample in phase_samples)
        for name in phase_samples[0]
    }
    result = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "cluster8": args.cluster8,
        "back_cols": args.back_cols,
        "correct": good,
        "correctness_message": message,
        "total_median_ms": statistics.median(samples),
        "total_samples_ms": samples,
        "phase_median_ms": medians,
        "phase_samples_ms": phase_samples,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
