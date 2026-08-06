"""E1151: avoid materializing discarded cross blocks in asymmetric splits."""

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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "f95c8f85517be87df1751f691c543fc93f763bcc5469877725c0e5aae28bd4ed"
ORIGINAL = sub._asymmetric_split_finish


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _asymmetric_split_finish ",
        "def e1151_asymmetric_split_finish ",
        1,
    )
    def block(indent):
        old = (
            f"{indent}transformed =basis .mT @matrix @basis \n"
            f"{indent}children =torch .cat ((transformed [:,:rank ,:rank ],"
            "transformed [:,rank :,rank :],),dim =0 ,).contiguous ()\n"
        )
        new = (
            f"{indent}product =matrix @basis \n"
            f"{indent}low_child =basis [:,:,:rank ].mT @product [:,:,:rank ]\n"
            f"{indent}high_child =basis [:,:,rank :].mT @product [:,:,rank :]\n"
            f"{indent}children =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()\n"
        )
        return old, new

    for indent in ("        ", "    "):
        old, new = block(indent)
        if source.count(old) != 1:
            raise RuntimeError("asymmetric projection anchor changed")
        source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e1151_asymmetric_split_finish"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._asymmetric_split_finish = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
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


def paired(data, repeats):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(lambda enabled=enabled: parent(data, enabled))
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


SPECS = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "mixed1024": (60, 1024, 2, 770002, "mixed"),
}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=SPECS)
    parser.add_argument("--repeats", type=int, default=24)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    batch, n, cond, seed, case = SPECS[args.case]
    data = generate_input(batch, n, cond, benchmark_input_seed(seed), case)
    base = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1151 asymmetric shared-product diagonal children",
        "submission_sha256": digest,
        "case": args.case,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
    }
    del base, candidate
    if result["candidate_checker"][0]:
        result["timing"] = paired(data, args.repeats)
    output = ROOT / f"results/e1151_{args.case}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
