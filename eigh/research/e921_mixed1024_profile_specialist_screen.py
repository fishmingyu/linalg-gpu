"""E921: oracle-label screen of existing specialists on mixed1024 profiles.

Labels are used only to establish algorithm feasibility.  Any promoted route
must later replace them with invariant input statistics and pass rotations.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"


def data_and_labels():
    seed = benchmark_input_seed(770002)
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    torch.randn(
        (60, 1024, 1024),
        device="cuda",
        dtype=torch.float32,
        generator=generator,
    )
    weights = torch.tensor(reference._MIXED_WEIGHTS, device="cuda")
    labels = torch.multinomial(
        weights, 60, replacement=True, generator=generator
    )
    if not bool((labels == 0).any()):
        position = int(
            torch.randint(0, 60, (1,), device="cuda", generator=generator)
        )
        labels[position] = 0
    elif bool((labels == 0).all()):
        position = int(
            torch.randint(0, 60, (1,), device="cuda", generator=generator)
        )
        labels[position] = int(
            torch.randint(
                1,
                len(reference._MIXED_PROFILES),
                (1,),
                device="cuda",
                generator=generator,
            )
        )
    data = generate_input(60, 1024, 2, seed, "mixed")
    return data, labels


@contextmanager
def count_eigh():
    original = torch.linalg.eigh
    calls = []

    def wrapped(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapped
    try:
        yield calls
    finally:
        torch.linalg.eigh = original


def dense_route(matrix, aggressive):
    kwargs = {"low_precision_sign": aggressive}
    if aggressive:
        kwargs.update(
            leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
            child_complete_qr=True,
        )
    return sub._dense_1024_specialized(matrix, **kwargs)


def nearrank_route(matrix):
    return sub._nearrank1024_eigh(
        matrix,
        low_precision_projector=False,
        low_precision_sign=True,
    )


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data, labels = data_and_labels()
    output = {}
    profile_names = ("spectrum", "psd", "rankdef", "nearrank", "band", "rowscale")
    for name in profile_names:
        profile_id = reference._MIXED_PROFILES.index(name)
        local = data[labels == profile_id].contiguous()
        functions = {
            "owned_exact": lambda local=local: sub._e549_owned_exact1024(local),
            "dense_aggressive": lambda local=local: dense_route(local, True),
            "dense_conservative": lambda local=local: dense_route(local, False),
        }
        if name in ("rankdef", "nearrank"):
            functions["nearrank_specialist"] = (
                lambda local=local: nearrank_route(local)
            )
        rows = {}
        for variant, function in functions.items():
            try:
                with count_eigh() as calls:
                    result = function()
                    torch.cuda.synchronize()
                checker = check_implementation(local, result)
                full_fallback = any(
                    call[-2:] == [1024, 1024] for call in calls
                )
                timing = None
                if checker[0] and not full_fallback:
                    function(); torch.cuda.synchronize()
                    samples = [elapsed(function) for _ in range(7)]
                    timing = {
                        "median_ms": statistics.median(samples),
                        "samples_ms": samples,
                    }
                rows[variant] = {
                    "checker": list(checker),
                    "eigh_calls": calls,
                    "full_fallback": full_fallback,
                    "timing": timing,
                }
            except Exception as error:
                rows[variant] = {"error": f"{type(error).__name__}: {error}"}
            print(name, variant, rows[variant], flush=True)
        output[name] = {"count": int(local.shape[0]), "variants": rows}
    result = {
        "experiment": "E921 mixed1024 oracle profile specialist screen",
        "submission_sha256": digest,
        "profiles": output,
    }
    path = ROOT / "results/e921_mixed1024_profile_specialist_screen_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
