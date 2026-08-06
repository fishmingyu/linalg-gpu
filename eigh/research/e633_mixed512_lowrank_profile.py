"""Nested CUDA-event profile of the mixed512 lowrank specialist."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
NAMES = (
    "_rankdef_cqr128",
    "_rankdef_cqr192",
    "_rankdef_cqr96",
    "_rankdef_householder_complement",
    "_e212_mixed_lowrank_root_split",
    "_e212_mixed_lowrank_child_split",
    "_e204_rankdef_n96_eigh",
    "_e212_mixed_positive384_eigh",
    "_certify_eigh_output",
)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    lowrank = data[sub.mixed_profile_masks(data)["lowrank"]].contiguous()
    print(f"shape={tuple(lowrank.shape)}", flush=True)
    sub._e212_mixed_lowrank512(lowrank); torch.cuda.synchronize()
    records = []
    originals = {}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            shape = tuple(args[0].shape) if args and hasattr(args[0], "shape") else None
            begin.record(); output = __original(*args, **kwargs); end.record()
            records.append((__name, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = sub._e212_mixed_lowrank512(lowrank); end.record()
    end.synchronize()
    for name, original in originals.items():
        setattr(sub, name, original)
    print(f"total_ms={begin.elapsed_time(end):.6f}", flush=True)
    for index, (name, shape, start, stop) in enumerate(records):
        print(
            f"{index:02d} {name:38s} shape={str(shape):20s} "
            f"ms={start.elapsed_time(stop):.6f}", flush=True,
        )
    print(f"check={check_implementation(lowrank, output)}", flush=True)


if __name__ == "__main__":
    main()
