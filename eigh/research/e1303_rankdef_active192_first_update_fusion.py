"""E1303: fuse rankdef active192 QR's first copy/cast/update boundary."""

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
OUTPUT = ROOT / "results/e1303_rankdef_active192_first_update_fusion.json"
ORIGINAL = sub._rankdef_small_active_complete
CONFIG = None
CONFIGS = {
    "m64n32w4s2": (64, 32, 4, 2),
    "m64n64w8s2": (64, 64, 8, 2),
    "m32n64w4s2": (32, 64, 4, 2),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def update(source, panel, transformed, output):
    fused_update(source, panel, transformed, output, CONFIG)


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _rankdef_small_active_complete (",
        "def e1303_rankdef_small_active_complete (",
        1,
    )
    old = """                transformed =triangular @(v32 .mT @trailing_input )
                torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
"""
    new = """                transformed =triangular @(v32 .mT @trailing_input )
                if offset ==0 :
                    _e1303_update (trailing_input ,v16 ,transformed ,trailing_output )
                else :
                    torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
"""
    if source.count(old) != 1:
        raise RuntimeError("rankdef active update anchor changed")
    namespace = dict(sub.__dict__)
    namespace["_e1303_update"] = update
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1303_rankdef_small_active_complete"]


CANDIDATE = build_candidate()


@contextmanager
def patched(config, capture=None):
    global CONFIG
    CONFIG = config
    if capture is None:
        sub._rankdef_small_active_complete = (
            CANDIDATE if config is not None else ORIGINAL
        )
    else:
        def wrapped(matrix):
            if matrix.shape[-2:] == (384, 192):
                capture.append(matrix.detach().clone())
            return ORIGINAL(matrix)
        sub._rankdef_small_active_complete = wrapped
    try:
        yield
    finally:
        sub._rankdef_small_active_complete = ORIGINAL
        CONFIG = None


@torch.no_grad()
def parent(data, config):
    with patched(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def stage(seed, config):
    global CONFIG
    if config is None:
        return ORIGINAL(seed)
    CONFIG = config
    try:
        return CANDIDATE(seed)
    finally:
        CONFIG = None


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    captured = []
    with patched(None, capture=captured):
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    if len(captured) != 1:
        raise RuntimeError(f"active192 capture count {len(captured)}")
    seed = captured[0]
    baseline = stage(seed, None)
    variants = {}
    for name, config in CONFIGS.items():
        trial = stage(seed, config)
        row = {
            "config": list(config),
            "equal": bool(torch.equal(baseline, trial)),
            "max_abs": float((baseline - trial).abs().amax()),
        }
        del trial
        if row["equal"]:
            row["timing"] = paired(
                lambda: stage(seed, None),
                lambda config=config: stage(seed, config),
                24,
            )
        variants[name] = row
        print(name, json.dumps(row, indent=2), flush=True)
    del baseline
    selected_name, selected_row = max(
        ((name, row) for name, row in variants.items() if row["equal"]),
        key=lambda item: item[1]["timing"]["paired_saving_median_ms"],
    )
    selected = tuple(selected_row["config"])
    old = parent(data, None)
    new = parent(data, selected)
    equality = {
        "q": bool(torch.equal(old[0], new[0])),
        "l": bool(torch.equal(old[1], new[1])),
        "q_max_abs": float((old[0] - new[0]).abs().amax()),
        "l_max_abs": float((old[1] - new[1]).abs().amax()),
    }
    checker = list(check_implementation(data, new))
    del old, new
    parent_timing = None
    if equality["q"] and equality["l"] and checker[0]:
        parent_timing = paired(
            lambda: parent(data, None),
            lambda: parent(data, selected),
            32,
        )
    result = {
        "experiment": "E1303 rankdef active192 first update fusion",
        "submission_sha256": EXPECTED,
        "seed_shape": list(seed.shape),
        "variants": variants,
        "selected": {"name": selected_name, "config": list(selected)},
        "parent_equality": equality,
        "checker": checker,
        "parent_timing": parent_timing,
        "decision": (
            "PROMOTE_COMPONENT"
            if parent_timing is not None
            and parent_timing["paired_saving_median_ms"] >= 0.08
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
