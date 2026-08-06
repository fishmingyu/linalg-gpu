"""A/B each of the three LAPACK child P^4 CQR checkpoints."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub._lapack_even_child_one_sided256


def make_candidate(skip):
    source = inspect.getsource(ORIGINAL)
    name = f"e488_child_skip{skip}"
    source = source.replace(
        "def _lapack_even_child_one_sided256(", f"def {name}(", 1
    )
    old = '''    for _ in range(1, 4):
        low = low_operator @ low
        low = _lapack_child_cqr128(low)'''
    new = f'''    for checkpoint in range(3):
        low = low_operator @ low
        if checkpoint == {skip}:
            low = normalize_columns_(low)
        else:
            low = _lapack_child_cqr128(low)'''
    if source.count(old) != 1:
        raise RuntimeError("child checkpoint loop changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[name]


CANDIDATES = tuple(make_candidate(index) for index in range(3))


@contextmanager
def patched(function):
    sub._lapack_even_child_one_sided256 = function
    try:
        yield
    finally:
        sub._lapack_even_child_one_sided256 = ORIGINAL


def parent(data, function=None):
    if function is None:
        return sub.custom_kernel(data)
    with patched(function):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    variants = [("production", None)] + [
        (f"skip{index}", function)
        for index, function in enumerate(CANDIDATES)
    ]
    valid=[]
    for name,function in variants:
        try: parent(data,function); valid.append((name,function))
        except Exception as error:
            torch.cuda.synchronize(); print(f"warm {name} ERROR {type(error).__name__}: {error}",flush=True)
    torch.cuda.synchronize(); samples={name:[] for name,_ in valid}
    for repeat in range(14):
        order=valid if repeat%2==0 else reversed(valid)
        for name,function in order:
            clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
            begin.record(); output=parent(data,function); end.record(); end.synchronize()
            samples[name].append(begin.elapsed_time(end)); del output
    baseline=statistics.median(samples["production"])
    for name,function in valid:
        output=parent(data,function); median=statistics.median(samples[name])
        print(
            f"{name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check16={check_implementation(data[:16],(output[0][:16],output[1][:16]))}",
            flush=True,
        )


if __name__ == "__main__": main()
