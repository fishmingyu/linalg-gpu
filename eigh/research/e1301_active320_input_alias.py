"""E1301: alias the already-contiguous active320 QR input.

The specialized active320 path allocates physical 512x320 storage, then
copies a contiguous 512x320 input into it before the first panel reads it.
The input is immutable and the panel writes to a separate ``h`` allocation,
so the copy has no dataflow role.  Test the shared dense512/mixed512 path.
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


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3b572d5e371ddbef809f70e57420b12e710c4d99c66234ee291ea7a781943097"
OUTPUT = ROOT / "results/e1301_active320_input_alias.json"
ORIGINAL = sub.mixed_qr_active


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_qr_active (", "def e1301_mixed_qr_active (", 1
    )
    old = """    storage_columns =320 if compact_active320 else 512 
    data =torch .empty ((batch ,512 ,storage_columns ),device =matrix .device )
    data [:,:,:active_cols ]=matrix 
"""
    new = """    storage_columns =320 if compact_active320 else 512 
    if compact_active320 :
        data =matrix 
    else :
        data =torch .empty ((batch ,512 ,storage_columns ),device =matrix .device )
        data [:,:,:active_cols ]=matrix 
"""
    if source.count(old) != 1:
        raise RuntimeError("active320 input-copy anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e1301_mixed_qr_active"]


CANDIDATE = build_candidate()


@contextmanager
def patched(value, capture=None):
    if capture is None:
        sub.mixed_qr_active = CANDIDATE if value else ORIGINAL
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
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_seed(data):
    captured = []
    with patched(False, capture=captured):
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    if len(captured) != 1:
        raise RuntimeError(f"active320 capture count {len(captured)}")
    return captured[0]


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
    result = {
        "experiment": "E1301 active320 immutable input alias",
        "submission_sha256": EXPECTED,
        "cases": {},
    }
    for name, data in cases.items():
        seed, kwargs = capture_seed(data)
        old_stage = ORIGINAL(seed, **kwargs)
        new_stage = CANDIDATE(seed, **kwargs)
        old_parent = parent(data, False)
        new_parent = parent(data, True)
        row = {
            "seed_shape": list(seed.shape),
            "seed_contiguous": seed.is_contiguous(),
            "stage_equality": {
                "equal": bool(torch.equal(old_stage, new_stage)),
                "max_abs": float((old_stage - new_stage).abs().amax()),
            },
            "parent_equality": equality(old_parent, new_parent),
            "checker": list(check_implementation(data, new_parent)),
        }
        del old_stage, new_stage, old_parent, new_parent
        if (
            row["stage_equality"]["equal"]
            and row["parent_equality"]["q"]
            and row["parent_equality"]["l"]
            and row["checker"][0]
        ):
            row["stage_timing"] = paired(
                lambda seed=seed, kwargs=kwargs: ORIGINAL(seed, **kwargs),
                lambda seed=seed, kwargs=kwargs: CANDIDATE(seed, **kwargs),
                24,
            )
            row["parent_timing"] = paired(
                lambda data=data: parent(data, False),
                lambda data=data: parent(data, True),
                32,
            )
        result["cases"][name] = row
        print(name, json.dumps(row, indent=2), flush=True)
    result["decision"] = (
        "PROMOTE"
        if all(
            row.get("parent_timing", {}).get("paired_saving_median_ms", 0.0)
            >= 0.08
            for row in result["cases"].values()
        )
        else "NO_GO"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
