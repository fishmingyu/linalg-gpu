"""Source-locked nested and CUDA-kernel profile for E846 lowrank86."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "30db17d927c44e2dd262af591bf25d31fc327351d4e03c0447577b0103b6f1d7"
NAMES = (
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_householder_complement",
    "_e212_mixed_lowrank_root_split",
    "_e842_direct_n192_eigh",
    "_tensor_wy_backtransform_saved_",
    "_e212_mixed_positive384_eigh",
    "_certify_eigh_output",
)


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    lowrank = data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
    print(f"shape={tuple(lowrank.shape)}", flush=True)
    sub._e212_mixed_lowrank512(lowrank)
    torch.cuda.synchronize()

    records = []
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            local_depth = depth["value"]
            shape = (
                tuple(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    try:
        begin.record()
        output = sub._e212_mixed_lowrank512(lowrank)
        end.record()
        end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    print(f"nested_total_ms={begin.elapsed_time(end):.6f}", flush=True)
    for local_depth, name, shape, start, stop in records:
        print(
            f"{'  ' * local_depth}{name:38s} "
            f"shape={str(shape):20s} ms={start.elapsed_time(stop):.6f}",
            flush=True,
        )
    print(f"check={check_implementation(lowrank, output)}", flush=True)

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub._e212_mixed_lowrank512(lowrank)
        torch.cuda.synchronize()
    print(f"profile_check={check_implementation(lowrank, output)}", flush=True)
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total)
    rows = sorted(
        aggregate.items(), key=lambda item: item[1][1], reverse=True
    )
    for name, (count, microseconds) in rows[:30]:
        print(
            f"CUDA {microseconds / 1000.0:9.6f} ms "
            f"count={count:3d} mean={microseconds / count:9.3f} us {name}",
            flush=True,
        )


if __name__ == "__main__":
    main()
