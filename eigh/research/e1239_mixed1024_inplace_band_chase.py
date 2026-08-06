"""E1239: consume the owned-exact temporary band matrix in place.

``_e549_owned_exact1024`` always hands the chase an owned temporary: either
the result of dense-to-band reduction or a fresh concatenation with native
band rows.  The chase currently clones that full Bx1024x1024 tensor before
mutating it.  This prototype deletes only that redundant copy.
"""

from contextlib import contextmanager
import hashlib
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
EXPECTED = "30db6df4f40595e52714820c3755cd32246de0b65dc008c65782af75fd8ca01c"
OUTPUT = ROOT / "results/e1239_mixed1024_inplace_band_chase.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@torch.no_grad()
def inplace_chase(matrix):
    batch = matrix.shape[0]
    output = matrix
    reflectors = torch.empty(
        (batch, 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    sub._e1208_b32_main_kernel().launch(
        (batch * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles),
        (32, 8, 1),
        (output, batch),
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = inplace_chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def matrix(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, label in order:
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    production = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(data, candidate))
    timing = paired(data)
    rotations = []
    decision = "NO_GO"
    if checker[0] and timing["median_paired_saving_ms"] >= 0.05:
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            rotations.append({"rotation": rotation, "checker": check})
            if not check[0]:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1239 mixed1024 in-place temporary band chase",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
