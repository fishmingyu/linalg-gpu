"""E559: hybrid FP16/FP32 null-projector purification for nearrank1024.

Research only.  The production route deliberately uses six FP32 projector
squares because the all-FP16 variant occasionally loses one positive vector.
This script moves only an early prefix to FP16, then finishes the spectral
separation in FP32 and measures the complete guarded parent.
"""

from __future__ import annotations

import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub.nearrank1024_qr_candidate
SOURCE = inspect.getsource(ORIGINAL)
OLD = """    if low_precision_projector:
        projector = projector.to(torch.float16)
        for _ in range(6):
            projector = torch.bmm(projector, projector)
        projector = projector.to(torch.float32)
    else:
        for _ in range(6):
            projector = projector @ projector
"""
assert SOURCE.count(OLD) == 1


def make_candidate(half_steps: int):
    name = f"e559_h{half_steps}f{6 - half_steps}"
    # The production wrapper deliberately passes False.  A research candidate
    # must therefore force its schedule rather than keying on that flag.
    new = f"""    if True:
        projector = projector.to(torch.float16)
        for _ in range({half_steps}):
            projector = torch.bmm(projector, projector)
        projector = projector.to(torch.float32)
        for _ in range({6 - half_steps}):
            projector = projector @ projector
    else:
        for _ in range(6):
            projector = projector @ projector
"""
    source = SOURCE.replace(
        "def nearrank1024_qr_candidate(", f"def {name}(", 1
    ).replace(OLD, new, 1)
    exec(source, sub.__dict__)
    return sub.__dict__[name]


CANDIDATES = {f"h{h}f{6-h}": make_candidate(h) for h in range(1, 6)}


@torch.no_grad()
def guarded(data: torch.Tensor, candidate):
    original = sub.nearrank1024_qr_candidate
    sub.nearrank1024_qr_candidate = candidate
    try:
        return sub.custom_kernel(data)
    finally:
        sub.nearrank1024_qr_candidate = original


@torch.no_grad()
def paired(data: torch.Tensor, names: tuple[str, ...], repeats: int = 6):
    functions = {"base": lambda: sub.custom_kernel(data)}
    functions.update(
        {name: lambda fn=fn: guarded(data, fn) for name, fn in CANDIDATES.items() if name in names}
    )
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    outputs = {}
    order = tuple(functions)
    for repeat in range(repeats):
        sequence = order if repeat % 2 == 0 else tuple(reversed(order))
        for name in sequence:
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            outputs[name] = functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name in functions:
        print(
            f"{name:8s} median={statistics.median(samples[name]):.4f} "
            f"samples={samples[name]} check={check_implementation(data, outputs[name])}"
        )


def main() -> None:
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    paired(data, tuple(CANDIDATES), repeats=6)


if __name__ == "__main__":
    main()
