"""E1152: isolate which dense2048 split levels benefit from diagonal-only GEMMs."""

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


def build_candidate(minimum_n):
    source = inspect.getsource(ORIGINAL).replace(
        "def _asymmetric_split_finish ",
        f"def e1152_asymmetric_split_finish_{minimum_n} ",
        1,
    )
    old = (
        "    transformed =basis .mT @matrix @basis \n"
        "    children =torch .cat ((transformed [:,:rank ,:rank ],"
        "transformed [:,rank :,rank :],),dim =0 ,).contiguous ()\n"
    )
    new = (
        f"    if n >={minimum_n }:\n"
        "        product =matrix @basis \n"
        "        low_child =basis [:,:,:rank ].mT @product [:,:,:rank ]\n"
        "        high_child =basis [:,:,rank :].mT @product [:,:,rank :]\n"
        "        children =torch .cat ((low_child ,high_child ),dim =0 ).contiguous ()\n"
        "    else :\n"
        "        transformed =basis .mT @matrix @basis \n"
        "        children =torch .cat ((transformed [:,:rank ,:rank ],"
        "transformed [:,rank :,rank :],),dim =0 ,).contiguous ()\n"
    )
    if source.count(old) != 1:
        raise RuntimeError("non-complete projection anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[f"e1152_asymmetric_split_finish_{minimum_n}"]


CANDIDATES = {n: build_candidate(n) for n in (512, 1024, 2048)}


@contextmanager
def patched(minimum_n):
    sub._asymmetric_split_finish = (
        ORIGINAL if minimum_n == 0 else CANDIDATES[minimum_n]
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


def parent(data, minimum_n):
    with patched(minimum_n):
        return sub.custom_kernel(data)


def elapsed(data, minimum_n):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = parent(data, minimum_n)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("minimum_n", type=int, choices=(512, 1024, 2048))
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    base = parent(data, 0)
    candidate = parent(data, args.minimum_n)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1152 dense2048 projection level ablation",
        "minimum_n": args.minimum_n,
        "submission_sha256": digest,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "q_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((base[1] - candidate[1]).abs().amax()),
    }
    del base, candidate
    samples = {0: [], args.minimum_n: []}
    savings = []
    if result["candidate_checker"][0]:
        parent(data, 0)
        parent(data, args.minimum_n)
        torch.cuda.synchronize()
        for index in range(args.repeats):
            order = (
                (0, args.minimum_n)
                if index % 2 == 0
                else (args.minimum_n, 0)
            )
            row = {}
            for variant in order:
                row[variant] = elapsed(data, variant)
                samples[variant].append(row[variant])
            savings.append(row[0] - row[args.minimum_n])
        result["timing"] = {
            "base_median_ms": statistics.median(samples[0]),
            "candidate_median_ms": statistics.median(samples[args.minimum_n]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": args.repeats,
            "base_samples_ms": samples[0],
            "candidate_samples_ms": samples[args.minimum_n],
            "paired_savings_ms": savings,
        }
    output = ROOT / f"results/e1152_dense2048_minimum_n{args.minimum_n}.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
