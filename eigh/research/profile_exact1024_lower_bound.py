"""Lower-bound profile for a whole-batch two-stage n1024 eigensolver.

This deliberately profiles only already-correct orthogonal transforms.  It
does not modify ``submission.py`` and uses the evaluator's first actual mixed
benchmark input (declared seed + 42) on the default CUDA queue.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def timed(function, *, repeats: int, warmup: int = 2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")

    no_save_ms, no_save_samples = timed(
        lambda: sub.dense_to_band32(
            data, precision="tf32x3", save_panels=False
        ),
        repeats=args.repeats,
    )
    save_ms, save_samples = timed(
        lambda: sub.dense_to_band32(
            data, precision="tf32x3", save_panels=True
        ),
        repeats=args.repeats,
    )

    band, panels = sub.dense_to_band32(
        data, precision="tf32x3", save_panels=True
    )
    eye = torch.eye(1024, device=data.device, dtype=torch.float32)
    q = eye.expand(data.shape[0], -1, -1).clone()
    replay_ms, replay_samples = timed(
        lambda: sub.dense_panel_backtransform_fused(q.clone(), panels),
        repeats=args.repeats,
    )

    # Clone provides a useful memory-traffic floor for the two large
    # intermediate matrices used by the complete path.
    clone_ms, clone_samples = timed(
        lambda: q.clone(), repeats=args.repeats
    )

    result = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "batch": 60,
        "n": 1024,
        "panel_count": len(panels),
        "dense_to_band_no_save_ms": no_save_ms,
        "dense_to_band_no_save_samples_ms": no_save_samples,
        "dense_to_band_save_ms": save_ms,
        "dense_to_band_save_samples_ms": save_samples,
        "dense_panel_replay_identity_ms": replay_ms,
        "dense_panel_replay_identity_samples_ms": replay_samples,
        "clone_60x1024x1024_ms": clone_ms,
        "clone_samples_ms": clone_samples,
        "known_transform_subtotal_ms": save_ms + replay_ms,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
