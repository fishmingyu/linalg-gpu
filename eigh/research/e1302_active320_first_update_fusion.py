"""E1302: fuse active320 QR's first copy/cast/update boundary.

The first panel writes into a separate ``h`` allocation.  PyTorch therefore
copies the 512x224 trailing input into ``h`` before applying the FP16-panel
GEMM.  Reuse E1294's generic strided update to read the source, cast the
transformed operand in registers, accumulate in FP32, and write ``h`` once.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1294_lapack_root_strided_update import fused_update


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5ff47d140b4e3742d4ec017548611137a093b5a65364d14690b690fc16fa2ec0"
OUTPUT = ROOT / "results/e1302_active320_first_update_fusion.json"
ORIGINAL = sub.mixed_qr_active
CONFIG = None
CONFIGS = {
    "m64n32w4s2": (64, 32, 4, 2),
    "m64n64w8s2": (64, 64, 8, 2),
    "m32n64w4s2": (32, 64, 4, 2),
    "m32n32w4s2": (32, 32, 4, 2),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def first_update(source, panel, transformed, output):
    fused_update(source, panel, transformed, output, CONFIG)


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_qr_active (", "def e1302_mixed_qr_active (", 1
    )
    old = """            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
"""
    new = """            transformed =triangular @(v32 .mT @trailing_input )
            if compact_active320 and offset ==0 :
                _e1302_first_update (trailing_input ,v16 ,transformed ,trailing_output )
            else :
                torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
"""
    if source.count(old) != 1:
        raise RuntimeError("active320 update anchor changed")
    namespace = dict(sub.__dict__)
    namespace["_e1302_first_update"] = first_update
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1302_mixed_qr_active"]


CANDIDATE = build_candidate()


@contextmanager
def configured(config, capture=None):
    global CONFIG
    CONFIG = config
    if capture is None:
        sub.mixed_qr_active = CANDIDATE if config is not None else ORIGINAL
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
        CONFIG = None


@torch.no_grad()
def parent(data, config):
    with configured(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_seed(data):
    values = []
    with configured(None, capture=values):
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    if len(values) != 1:
        raise RuntimeError(len(values))
    return values[0]


@torch.no_grad()
def stage(seed, kwargs, config):
    global CONFIG
    if config is None:
        return ORIGINAL(seed, **kwargs)
    CONFIG = config
    try:
        return CANDIDATE(seed, **kwargs)
    finally:
        CONFIG = None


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
        "dense512": generate_input(
            640, 512, 2, benchmark_input_seed(1029), "dense"
        ),
        "mixed512": generate_input(
            640, 512, 2, benchmark_input_seed(770001), "mixed"
        ),
    }
    seeds = {name: capture_seed(data) for name, data in cases.items()}
    dense_seed, dense_kwargs = seeds["dense512"]
    baseline = stage(dense_seed, dense_kwargs, None)
    variants = {}
    for name, config in CONFIGS.items():
        trial = stage(dense_seed, dense_kwargs, config)
        row = {
            "config": list(config),
            "equal": bool(torch.equal(baseline, trial)),
            "max_abs": float((baseline - trial).abs().amax()),
        }
        del trial
        if row["equal"]:
            row["timing"] = paired(
                lambda: stage(dense_seed, dense_kwargs, None),
                lambda config=config: stage(dense_seed, dense_kwargs, config),
                20,
            )
        variants[name] = row
        print(name, json.dumps(row, indent=2), flush=True)
    del baseline
    valid = [
        (name, row)
        for name, row in variants.items()
        if row.get("equal")
    ]
    selected_name, selected_row = max(
        valid,
        key=lambda item: item[1]["timing"]["paired_saving_median_ms"],
    )
    selected = tuple(selected_row["config"])
    parents = {}
    for name, data in cases.items():
        old = parent(data, None)
        new = parent(data, selected)
        row = {
            "equality": equality(old, new),
            "checker": list(check_implementation(data, new)),
        }
        del old, new
        if row["equality"]["q"] and row["equality"]["l"] and row["checker"][0]:
            row["timing"] = paired(
                lambda data=data: parent(data, None),
                lambda data=data: parent(data, selected),
                32,
            )
        parents[name] = row
        print(name, json.dumps(row, indent=2), flush=True)
    result = {
        "experiment": "E1302 active320 first update fusion",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "selected": {"name": selected_name, "config": list(selected)},
        "parents": parents,
    }
    result["decision"] = (
        "PROMOTE"
        if all(
            row.get("timing", {}).get("paired_saving_median_ms", 0.0) >= 0.08
            for row in parents.values()
        )
        else "NO_GO"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
