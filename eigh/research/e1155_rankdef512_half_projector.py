"""E1155: FP16 projector-power screen for the batch-640 rankdef path."""

from contextlib import contextmanager
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1154_mixed512_lowrank_half_projector import (
    identity_minus_scaled_half,
)
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "020bc833b2bf0cadf45f977e42b5f3ff1599420e6f88e20aa64d43abde0c1f83"
ORIGINAL = sub._rankdef_eigh_512_guarded


def build_candidate(half_steps):
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_eigh_512_guarded ",
        f"def e1155_rankdef_half{half_steps} ",
        1,
    )
    old = (
        "        projector =_identity_minus_scaled (data ,upper )\n"
        "        for _ in range (5 ):\n"
        "            projector =projector @projector \n"
    )
    new = (
        "        projector =identity_minus_scaled_half (data ,upper )\n"
        "        for iteration in range (5 ):\n"
        "            projector =projector @projector \n"
        f"            if iteration +1 =={half_steps} :\n"
        "                projector =projector .float ()\n"
    )
    if source.count(old) != 1:
        raise RuntimeError("rankdef projector-power anchor changed")
    namespace = dict(sub.__dict__)
    namespace["identity_minus_scaled_half"] = identity_minus_scaled_half
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e1155_rankdef_half{half_steps}"]


CANDIDATES = {steps: build_candidate(steps) for steps in (2, 3, 4, 5)}


@contextmanager
def patched(half_steps):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if half_steps == 0 else CANDIDATES[half_steps]
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def parent(data, half_steps):
    with patched(half_steps):
        return sub.custom_kernel(data)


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


def paired(data, half_steps, repeats):
    functions = {
        False: lambda: parent(data, 0),
        True: lambda: parent(data, half_steps),
    }
    functions[False]()
    functions[True]()
    functions[True]()
    functions[False]()
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(functions[enabled])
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


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("half_steps", type=int, choices=(2, 3, 4, 5))
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    base = parent(data, 0)
    candidate = parent(data, args.half_steps)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1155 rankdef512 FP16 projector powers",
        "half_steps": args.half_steps,
        "submission_sha256": digest,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
    }
    del base, candidate
    if result["candidate_checker"][0]:
        result["timing"] = paired(data, args.half_steps, args.pairs)
    output = ROOT / f"results/e1155_rankdef_half_steps{args.half_steps}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
