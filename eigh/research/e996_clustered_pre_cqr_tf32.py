"""E996: tensor-core Gram only in clustered512's preliminary CQR170."""

from __future__ import annotations

import contextlib
from eval import _combine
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e996_clustered_pre_cqr_tf32_e33fa851.json"
ORIGINAL = sub._clustered512_eigh_qr


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build(
    name: str,
    gram_precision: str,
    inverse_precision: str,
    ridge: float,
    polish: bool = False,
):
    source = inspect.getsource(ORIGINAL).replace(
        "def _clustered512_eigh_qr(", f"def {name}(", 1
    )
    old = '''    low = cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )'''
    new = f'''    low = cholesky_orthonormalize(
        low,
        passes=1,
        ridge={ridge!r},
        gram_precision="{gram_precision}",
        inverse_precision="{inverse_precision}",
    )'''
    if polish:
        new += '''
    torch.set_float32_matmul_precision("high")
    pre_gram = low.mT @ low
    pre_gram.mul_(-0.5)
    pre_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    low = low @ pre_gram'''
    if source.count(old) != 1:
        raise RuntimeError("clustered preliminary CQR anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


CANDIDATES = {
    "tf32_ieee_solve": build(
        "_e996_clustered_tf32_ieee", "high", "highest", 1.0e-6
    ),
    "tf32_tf32_solve": build(
        "_e996_clustered_tf32_tf32", "high", "high", 1.0e-6
    ),
    "tf32_ridge1e3": build(
        "_e996_clustered_tf32_ridge1e3", "high", "highest", 1.0e-3
    ),
    "tf32_ridge3e3": build(
        "_e996_clustered_tf32_ridge3e3", "high", "highest", 3.0e-3
    ),
    "tf32_ridge1e3_newton": build(
        "_e996_clustered_tf32_ridge1e3_newton",
        "high",
        "highest",
        1.0e-3,
        True,
    ),
}


def matrix_for(rotation=None):
    declared = 770004 if rotation is None else _combine(770004, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "clustered"
    )


@contextlib.contextmanager
def variant(mode):
    sub._clustered512_eigh_qr = ORIGINAL if mode is None else CANDIDATES[mode]
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL


@torch.no_grad()
def parent(data, mode, trace=False):
    fallbacks = []
    original_eigh = torch.linalg.eigh

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    with variant(mode):
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(data)
            if trace:
                torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, fallbacks


def elapsed(data, mode):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output, _ = parent(data, mode); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, mode, pairs=30):
    for local in (None, mode, mode, None):
        parent(data, local)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = (None, mode) if not index & 1 else (mode, None)
        row = {local: elapsed(data, local) for local in order}
        base.append(row[None]); candidate.append(row[mode])
        savings.append(row[None] - row[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix_for()
    rows = {}
    for mode in CANDIDATES:
        try:
            output, fallbacks = parent(data, mode, trace=True)
            checker = list(check_implementation(data, output))
            timing = paired(data, mode) if checker[0] and not fallbacks else None
            rows[mode] = {
                "checker": checker,
                "fallbacks": fallbacks,
                "timing": timing,
                "error": None,
            }
        except Exception as error:
            rows[mode] = {
                "checker": [False, str(error)],
                "fallbacks": [],
                "timing": None,
                "error": type(error).__name__,
            }
        print(mode, rows[mode], flush=True)
    eligible = [
        mode for mode, row in rows.items()
        if row["checker"][0] and not row["fallbacks"]
        and row["timing"]["paired_saving_median_ms"] >= 0.25
        and row["timing"]["wins"] >= 24
    ]
    selected = max(
        eligible,
        key=lambda mode: rows[mode]["timing"]["paired_saving_median_ms"],
        default=None,
    )
    rotations = []
    if selected is not None:
        for rotation in (
            17, 5907, 99173, 20260703, 1, 2, 3, 42, 123, 999,
            1729, 65537, 314159, 8675309, 271828,
        ):
            local = matrix_for(rotation)
            output, fallbacks = parent(local, selected, trace=True)
            checker = list(check_implementation(local, output))
            row = {
                "rotation": rotation,
                "checker": checker,
                "fallbacks": fallbacks,
            }
            rotations.append(row)
            print("rotation", row, flush=True)
            if not checker[0]:
                break
    decision = (
        "PROMOTE"
        if selected is not None
        and len(rotations) == 15
        and all(row["checker"][0] and not row["fallbacks"] for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E996 clustered preliminary CQR TF32 Gram",
        "submission_sha256": digest,
        "variants": rows,
        "selected": selected,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
