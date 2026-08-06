"""E1154: use FP16 tensor GEMMs for the lowrank null-projector powers."""

from contextlib import contextmanager
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "020bc833b2bf0cadf45f977e42b5f3ff1599420e6f88e20aa64d43abde0c1f83"
ORIGINAL = sub._e212_mixed_lowrank512
ROTATIONS = (17, 5907, 99173, 20260703)


def identity_minus_scaled_half(matrix, scale):
    output = torch.empty_like(matrix, dtype=torch.float16)
    total = matrix.numel()
    sub._identity_minus_scaled_kernel[(sub.triton.cdiv(total, 4096),)](
        matrix,
        scale,
        output,
        total,
        n=matrix.shape[-1],
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


def build_candidate(half_steps):
    source = inspect.getsource(ORIGINAL).replace(
        "def _e212_mixed_lowrank512 ",
        f"def e1154_mixed_lowrank512_h{half_steps} ",
        1,
    )
    old = (
        "        projector =_identity_minus_scaled (data ,upper )\n"
        "        for _ in range (8 ):\n"
        "            projector =projector @projector \n"
    )
    new = (
        "        projector =identity_minus_scaled_half (data ,upper )\n"
        "        for iteration in range (8 ):\n"
        "            projector =projector @projector \n"
        f"            if iteration +1 =={half_steps} :\n"
        "                projector =projector .float ()\n"
    )
    if source.count(old) != 1:
        raise RuntimeError("lowrank projector-power anchor changed")
    namespace = dict(sub.__dict__)
    namespace["identity_minus_scaled_half"] = identity_minus_scaled_half
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e1154_mixed_lowrank512_h{half_steps}"]


CANDIDATES = {steps: build_candidate(steps) for steps in (4, 6, 7, 8)}


@contextmanager
def patched(half_steps):
    sub._e212_mixed_lowrank512 = (
        ORIGINAL if half_steps == 0 else CANDIDATES[half_steps]
    )
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL


def parent(data, half_steps):
    with patched(half_steps):
        return sub.custom_kernel(data)


def lowrank(data, half_steps):
    function = ORIGINAL if half_steps == 0 else CANDIDATES[half_steps]
    return function(data)


@torch.no_grad()
def capture_lowrank(data):
    captured = {}

    def wrapper(matrix):
        captured["matrix"] = matrix.detach().clone()
        return ORIGINAL(matrix)

    sub._e212_mixed_lowrank512 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL
    return captured["matrix"]


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, repeats):
    base()
    candidate()
    candidate()
    base()
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = ((False, base), (True, candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for enabled, function in order:
            row[enabled] = elapsed(function)
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("half_steps", type=int, choices=(4, 6, 7, 8))
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix_for()
    route = capture_lowrank(data)
    if tuple(route.shape) != (86, 512, 512):
        raise RuntimeError(f"lowrank route drift: {route.shape}")
    base_route = lowrank(route, 0)
    candidate_route = lowrank(route, args.half_steps)
    base_parent = parent(data, 0)
    candidate_parent = parent(data, args.half_steps)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1154 mixed512 lowrank FP16 projector powers",
        "half_steps": args.half_steps,
        "submission_sha256": digest,
        "route_shape": list(route.shape),
        "route_checker": list(check_implementation(route, candidate_route)),
        "parent_checker": list(check_implementation(data, candidate_parent)),
        "route_q_max_abs": float(
            (base_route[0] - candidate_route[0]).abs().amax()
        ),
        "route_l_max_abs": float(
            (base_route[1] - candidate_route[1]).abs().amax()
        ),
        "parent_q_max_abs": float(
            (base_parent[0] - candidate_parent[0]).abs().amax()
        ),
        "parent_l_max_abs": float(
            (base_parent[1] - candidate_parent[1]).abs().amax()
        ),
    }
    del base_route, candidate_route, base_parent, candidate_parent
    if result["route_checker"][0] and result["parent_checker"][0]:
        result["route_timing"] = paired(
            lambda: lowrank(route, 0),
            lambda: lowrank(route, args.half_steps),
            args.pairs,
        )
        result["parent_timing"] = paired(
            lambda: parent(data, 0),
            lambda: parent(data, args.half_steps),
            args.pairs,
        )
        rotations = []
        for seed in ROTATIONS:
            rotated = matrix_for(seed)
            output = parent(rotated, args.half_steps)
            rotations.append(
                {"seed": seed, "checker": list(check_implementation(rotated, output))}
            )
        result["rotations"] = rotations
    output = ROOT / f"results/e1154_mixed512_half_steps{args.half_steps}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
