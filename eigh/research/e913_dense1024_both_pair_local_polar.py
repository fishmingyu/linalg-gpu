"""E913: pair both dense1024 T192 nodes, then repair with one local polar step."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ORIGINAL = sub.compact_wy_orthogonalize_1024x384
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def compact_wy_orthogonalize_1024x384(",
        "def e913_compact_wy(",
        1,
    )
    old = '''    if paired_replay == "first":
        # Pure dense1024 tolerates one T192 association change but not both.
        # Pair the leading leaves and retain the second pair's two n96 nodes.
        nodes = [(0, first[0], first[1])] + list(second[2])
        if trailing_node is not None:
            nodes.append((384, trailing_node[0], trailing_node[2]))
    elif paired_replay and trailing_node is None:
'''
    new = '''    if paired_replay == "both_polar":
        nodes = [
            (0, first[0], first[1]),
            (192, second[0], second[1]),
        ]
        if trailing_node is not None:
            nodes.append((384, trailing_node[0], trailing_node[2]))
    elif paired_replay == "first":
        # Pure dense1024 tolerates one T192 association change but not both.
        # Pair the leading leaves and retain the second pair's two n96 nodes.
        nodes = [(0, first[0], first[1])] + list(second[2])
        if trailing_node is not None:
            nodes.append((384, trailing_node[0], trailing_node[2]))
    elif paired_replay and trailing_node is None:
'''
    if old not in source:
        raise RuntimeError("node-selection source drift")
    source = source.replace(old, new, 1)
    old = '''    torch.set_float32_matmul_precision(newton_precision)
    for _ in range(newton_steps):
'''
    new = '''    if paired_replay == "both_polar":
        torch.set_float32_matmul_precision("highest")
        gram = result.mT @ result
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram

    torch.set_float32_matmul_precision(newton_precision)
    for _ in range(newton_steps):
'''
    if old not in source:
        raise RuntimeError("newton source drift")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e913_compact_wy"]


CANDIDATE = build_candidate()


def candidate_compact(module, matrix, **kwargs):
    if matrix.shape[-1] == 512 and kwargs.get("complete", False):
        kwargs["paired_replay"] = "both_polar"
    return CANDIDATE(module, matrix, **kwargs)


@contextmanager
def patched(candidate):
    sub.compact_wy_orthogonalize_1024x384 = (
        candidate_compact if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = ORIGINAL


def data_for(rotation=None):
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared))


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


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    checks = []
    for rotation in (None, *ROTATIONS):
        data = data_for(rotation)
        output = parent(data, True)
        torch.cuda.synchronize()
        checker = check_implementation(data, output)
        checks.append({"rotation": rotation, "checker": list(checker)})
        print(rotation, checker, flush=True)

    data = data_for()
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for pair in range(32):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            local[candidate] = elapsed(
                lambda candidate=candidate: parent(data, candidate)
            )
            samples[candidate].append(local[candidate])
        savings.append(local[False] - local[True])
        print(pair, local, savings[-1], flush=True)

    result = {
        "experiment": "E913 dense1024 both T192 replay plus local polar",
        "submission_sha256": digest,
        "checks": checks,
        "timing": {
            "median_ms": {
                str(key): statistics.median(value)
                for key, value in samples.items()
            },
            "samples_ms": {str(key): value for key, value in samples.items()},
            "paired_savings_ms": savings,
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
        },
    }
    path = ROOT / "results/e913_dense1024_both_pair_local_polar_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
