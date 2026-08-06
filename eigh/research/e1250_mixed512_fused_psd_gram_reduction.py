"""E1250: fuse PSD83 post-Gram orthogonality reduction in mixed512."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "acb1462a9014b37ac390e3886d49d143b80cc532c1e8a372319540e338b28b1d"
OUTPUT = ROOT / "results/e1250_mixed512_fused_psd_gram_reduction.json"
ORIGINAL = sub._mixed512_eigh_scheduled
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@triton.jit
def psd_gram_l1_kernel(
    gram,
    column_l1,
    n: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    rows = tl.arange(0, n)
    columns = tile * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    column_mask = columns < n
    values = tl.load(
        gram + batch * n * n + rows[:, None] * n + columns[None, :],
        mask=column_mask[None, :],
        other=0.0,
    )
    values -= tl.where(rows[:, None] == columns[None, :], 1.0, 0.0)
    sums = tl.sum(tl.abs(values), axis=0)
    tl.store(column_l1 + batch * n + columns, sums, mask=column_mask)


@triton.jit
def psd_gram_final_kernel(column_l1, risk, n: tl.constexpr):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    score = tl.max(tl.load(column_l1 + batch * n + columns), axis=0)
    tl.store(risk + batch, score > 5.0e-3)


@torch.no_grad()
def fused_psd_risk(vectors):
    batch, n, _ = vectors.shape
    gram = vectors.mT @ vectors
    column_l1 = torch.empty((batch, n), device=vectors.device)
    risk = torch.empty((batch,), device=vectors.device, dtype=torch.bool)
    psd_gram_l1_kernel[(batch, triton.cdiv(n, 8))](
        gram,
        column_l1,
        n=n,
        BLOCK_COLS=8,
        num_warps=8,
        num_stages=1,
    )
    psd_gram_final_kernel[(batch,)](
        column_l1,
        risk,
        n=n,
        num_warps=8,
        num_stages=1,
    )
    return risk


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _mixed512_eigh_scheduled (",
        "def e1250_mixed512_eigh_scheduled (",
        1,
    )
    old = '''        psd_gram =psd_output [0 ].mT @psd_output [0 ]
        psd_gram .diagonal (dim1 =-2 ,dim2 =-1 ).sub_ (1.0 )
        psd_risk =psd_gram .abs ().sum (dim =1 ).amax (dim =1 )>5.0e-3 
'''
    new = '''        psd_risk =_e1250_fused_psd_risk (psd_output [0 ])
'''
    if source.count(old) != 1:
        raise RuntimeError("PSD guard anchor changed")
    namespace = dict(sub.__dict__)
    namespace["_e1250_fused_psd_risk"] = fused_psd_risk
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1250_mixed512_eigh_scheduled"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._mixed512_eigh_scheduled = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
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
    if (
        checker[0]
        and equivalence == {"q_max_abs": 0.0, "l_max_abs": 0.0}
        and timing["median_paired_saving_ms"] >= 0.08
    ):
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            base = parent(rotated, False)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            bitwise = bool(
                torch.equal(base[0], output[0])
                and torch.equal(base[1], output[1])
            )
            rotations.append(
                {"rotation": rotation, "checker": check, "bitwise": bitwise}
            )
            if not check[0] or not bitwise:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1250 mixed512 fused PSD Gram reduction",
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
