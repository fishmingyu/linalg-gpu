"""E1508: construct the first active320 replay block without a full identity.

The first reverse replay only touches q[:, 192:, 192:].  Form that block with
beta=0, add its diagonal, and initialize only the still-unwritten complement
of q.  This tests deletion of the full 512x512 identity write/read boundary.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1508_active320_partial_identity_replay.json"
ORIGINAL = sub.mixed_qr_active


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def partial_identity_after_first_replay(
    q,
    total: tl.constexpr,
    N: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < total
    local = index % (N * N)
    row = local // N
    col = local - row * N
    active = (row >= OFFSET) & (col >= OFFSET)
    diagonal = row == col
    outside = mask & ~active
    tl.store(q + index, tl.where(diagonal, 1.0, 0.0), mask=outside)
    active_diagonal = mask & active & diagonal
    value = tl.load(q + index, mask=active_diagonal, other=0.0)
    tl.store(q + index, value + 1.0, mask=active_diagonal)


def finish_q(q: torch.Tensor) -> None:
    total = q.numel()
    partial_identity_after_first_replay[(triton.cdiv(total, 1024),)](
        q,
        total=total,
        N=512,
        OFFSET=192,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_qr_active (", "def e1508_mixed_qr_active (", 1
    )
    old_q = """    q =(_e162_batched_identity512 (batch ,matrix .device )if complete else torch .eye (512 ,device =matrix .device )[:,:width ].expand (batch ,-1 ,-1 ).clone ())
"""
    new_q = """    q =(torch .empty ((batch ,512 ,512 ),device =matrix .device )if complete and compact_active320 else (_e162_batched_identity512 (batch ,matrix .device )if complete else torch .eye (512 ,device =matrix .device )[:,:width ].expand (batch ,-1 ,-1 ).clone ()))
"""
    old_update = """        torch .baddbmm (active ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active )
        first_replay =False 
"""
    new_update = """        if first_replay and complete and compact_active320 :
            torch .baddbmm (active ,v32 ,transformed ,beta =0.0 ,alpha =-1.0 ,out =active )
            _e1508_finish_q (q )
        else :
            torch .baddbmm (active ,v32 ,transformed ,beta =1.0 ,alpha =-1.0 ,out =active )
        first_replay =False 
"""
    if source.count(old_q) != 1 or source.count(old_update) != 1:
        raise RuntimeError("mixed_qr_active anchor changed")
    namespace = dict(sub.__dict__)
    namespace["_e1508_finish_q"] = finish_q
    source = source.replace(old_q, new_q, 1).replace(old_update, new_update, 1)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1508_mixed_qr_active"]


CANDIDATE = build_candidate()


@contextmanager
def configured(candidate: bool, capture=None):
    if capture is None:
        sub.mixed_qr_active = CANDIDATE if candidate else ORIGINAL
    else:
        def wrapped(matrix, **kwargs):
            if matrix.shape[-1] == 320:
                capture.append((matrix.detach().clone(), dict(kwargs)))
            return ORIGINAL(matrix, **kwargs)
        sub.mixed_qr_active = wrapped
    try:
        yield
    finally:
        sub.mixed_qr_active = ORIGINAL


@torch.no_grad()
def parent(data, candidate: bool):
    with configured(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_seed(data):
    values = []
    with configured(False, capture=values):
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    if len(values) != 1:
        raise RuntimeError(len(values))
    return values[0]


@torch.no_grad()
def stage(seed, kwargs, candidate: bool):
    return (CANDIDATE if candidate else ORIGINAL)(seed, **kwargs)


def equality(old, new):
    return {
        "q": bool(torch.equal(old[0], new[0])),
        "l": bool(torch.equal(old[1], new[1])),
        "q_max_abs": float((old[0] - new[0]).abs().amax()),
        "l_max_abs": float((old[1] - new[1]).abs().amax()),
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = {
        "dense512": generate_input(640, 512, 2, benchmark_input_seed(1029), "dense"),
        "mixed512": generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed"),
    }
    seeds = {name: capture_seed(data) for name, data in cases.items()}
    stages = {}
    for name, (seed, kwargs) in seeds.items():
        old = stage(seed, kwargs, False)
        new = stage(seed, kwargs, True)
        stages[name] = {
            "equal": bool(torch.equal(old, new)),
            "max_abs": float((old - new).abs().amax()),
            "timing": paired(
                lambda seed=seed, kwargs=kwargs: stage(seed, kwargs, False),
                lambda seed=seed, kwargs=kwargs: stage(seed, kwargs, True),
                32,
            ),
        }
        del old, new
        print(name, "stage", json.dumps(stages[name], indent=2), flush=True)
    parents = {}
    for name, data in cases.items():
        old = parent(data, False)
        new = parent(data, True)
        parents[name] = {
            "equality": equality(old, new),
            "checker": list(check_implementation(data, new)),
            "timing": paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                32,
            ),
        }
        del old, new
        print(name, "parent", json.dumps(parents[name], indent=2), flush=True)
    result = {
        "experiment": "E1508 active320 partial identity first replay",
        "submission_sha256": EXPECTED,
        "stages": stages,
        "parents": parents,
        "decision": "PROMOTE" if all(
            row["checker"][0]
            and row["timing"]["paired_saving_median_ms"] >= 0.08
            for row in parents.values()
        ) else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
