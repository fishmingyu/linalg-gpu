"""E1084: split the two products in clustered QR's trailing update."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research.e1080_clustered_active_qr_high import matrix
from research.e1081_clustered_qr_precision_segments import digest, paired, patched, parent


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1084_clustered_trailing_split_precision.json"
ORIGINAL = sub._clustered_qr_active176_compact


def build(mode):
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered_qr_active176_compact (", f"def e1084_{mode} (", 1
    )
    old = '''            transformed =triangular @(v32 .mT @trailing_input )
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
'''
    if mode == "inner":
        new = '''            torch .set_float32_matmul_precision ("high")
            projection =v32 .mT @trailing_input 
            torch .set_float32_matmul_precision ("highest")
            transformed =triangular @projection 
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
'''
    else:
        new = '''            projection =v32 .mT @trailing_input 
            torch .set_float32_matmul_precision ("high")
            transformed =triangular @projection 
            torch .set_float32_matmul_precision ("highest")
            torch .baddbmm (trailing_input ,v16 ,transformed .half (),beta =1.0 ,alpha =-1.0 ,out =trailing_output ,out_dtype =torch .float32 ,)
'''
    if source.count(old) != 1:
        raise RuntimeError("trailing anchor changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace[f"e1084_{mode}"]


CANDIDATES = {mode: build(mode) for mode in ("inner", "outer")}


@torch.no_grad()
def call(data, mode):
    original = sub._clustered_qr_active176_compact
    sub._clustered_qr_active176_compact = CANDIDATES[mode]
    try:
        return sub.custom_kernel(data)
    finally:
        sub._clustered_qr_active176_compact = original


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    rows = {}
    for mode, candidate in CANDIDATES.items():
        # Reuse E1081's paired harness by temporarily presenting this variant
        # under its trailing key.
        import research.e1081_clustered_qr_precision_segments as harness
        saved = harness.CANDIDATES["trailing"]
        harness.CANDIDATES["trailing"] = candidate
        try:
            output = call(data, mode)
            checker = list(check_implementation(data, output)); del output
            timing = harness.paired(data, "trailing") if checker[0] else None
        finally:
            harness.CANDIDATES["trailing"] = saved
        rows[mode] = {"checker": checker, "timing": timing}
        print(mode, rows[mode], flush=True)
    result = {
        "experiment": "E1084 clustered trailing split precision",
        "submission_sha256": EXPECTED,
        "rows": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
