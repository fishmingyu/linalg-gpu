"""Combine cheaper inertia probing and child-polar removal in E503."""

from __future__ import annotations

import inspect
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_E208 = sub._e208_dense1024_leaf_eigh


def LEAF_NO_NEWTON(leaves):
    return ORIGINAL_E208(leaves, final_newton=False)


SOURCE=inspect.getsource(sub._e503_large_dense_recursive512_leaf)


def compile_recursive(name,probes):
    source=SOURCE.replace(
        "def _e503_large_dense_recursive512_leaf(",f"def {name}(",1
    )
    source=source.replace(
        '        center_mode="uniform_newton",\n',
        f'        center_mode="uniform_newton",\n        center_probe_iterations={probes},\n',1,
    )
    local=dict(sub.__dict__);exec(source,local);return local[name]


PROBE5=compile_recursive("recursive_probe5",5)


def make_leaf(probe5,skip_child):
    recursive=PROBE5 if probe5 else sub._e503_large_dense_recursive512_leaf
    if not skip_child:return recursive
    def wrapped(data):
        original=sub._e208_dense1024_leaf_eigh
        sub._e208_dense1024_leaf_eigh=LEAF_NO_NEWTON
        try:return recursive(data)
        finally:sub._e208_dense1024_leaf_eigh=original
    return wrapped


def parent(data,leaf):
    original=sub._e503_large_dense_recursive512_leaf
    sub._e503_large_dense_recursive512_leaf=leaf
    try:return sub.custom_kernel(data)
    finally:sub._e503_large_dense_recursive512_leaf=original


def timed(function,repeats=14):
    function();torch.cuda.synchronize();samples=[];output=None
    for _ in range(repeats):
        clear_l2_cache();a=torch.cuda.Event(True);b=torch.cuda.Event(True)
        a.record();output=function();b.record();b.synchronize();samples.append(a.elapsed_time(b))
    return statistics.median(samples),samples,output


@torch.no_grad()
def main():
    data=generate_input(8,2048,1,benchmark_input_seed(224466),"dense")
    variants=(
        ("production",make_leaf(False,False)),
        ("skip_child",make_leaf(False,True)),
        ("probe5",make_leaf(True,False)),
        ("probe5_skip_child",make_leaf(True,True)),
    )
    for name,leaf in variants:
        median,samples,output=timed(lambda f=leaf:parent(data,f))
        print(f"{name} median={median:.6f} samples={samples} check={check_implementation(data,output)}",flush=True)


if __name__=="__main__":main()
