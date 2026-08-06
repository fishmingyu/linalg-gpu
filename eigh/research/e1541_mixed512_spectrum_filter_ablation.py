"""E1541: screen the two surviving spectrum operator-filter GEMMs.

After E1538 removed the final CQR, complete QR may make one of the adjacent
subspace filters redundant.  Screen each filter independently on the complete
mixed512 parent; this is a mathematical work-deletion experiment, not a
tiling change.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "ff7382a771ac5cee038d9713a749da3686aadee5e679680510c73177159a5d33"
OUTPUT = ROOT / "results/e1541_mixed512_spectrum_filter_ablation.json"
ORIGINAL = sub._e484_mixed_spectrum_pre


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, mode):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        ratio = 10.0 ** (2.0 / 511.0)
        energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
        scale = data.square().sum(dim=(-2, -1)).sqrt() / (energy**0.5)
        sign = sub._scale_matrix_half(data, scale, coefficient=1.2)
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = sub._e483_half_sign_projector(sign)
        operator = projector @ projector
        operator = operator @ operator
        indices = operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        low = operator.gather(2, indices[:, None, :].expand(-1, n, -1)).contiguous()
        if mode != "skip_first":
            low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(low, passes=1, ridge=1.0e-6)
        if mode != "skip_second":
            low = operator @ low
        basis = sub._lapack_active256_complete(low.contiguous())
        low = basis[:, :, :rank]
        high = basis[:, :, rank:]
        transformed = basis.mT @ data @ basis
        leaves = torch.cat((transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0).contiguous()
        return leaves, (data, low, high)
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(mode):
    sub._e484_mixed_spectrum_pre = ORIGINAL if mode == "base" else lambda data: candidate(data, mode)
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def paired(data, mode, pairs=32):
    for _ in range(4):
        parent(data, "base"); parent(data, mode)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = ("base", mode) if index % 2 == 0 else (mode, "base")
        local = {}
        for selected in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); parent(data, selected); end.record(); end.synchronize()
            local[selected] = float(begin.elapsed_time(end))
        base.append(local["base"]); trial.append(local[mode]); savings.append(local["base"] - local[mode])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    public = mixed()
    result = {
        "experiment": "E1541 mixed512 spectrum operator-filter ablation",
        "submission_sha256": EXPECTED,
        "modes": {},
    }
    for mode in ("skip_first", "skip_second"):
        audits = []
        for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
            data = public if rotation is None else mixed(rotation)
            output = parent(data, mode)
            torch.cuda.synchronize()
            row = {"rotation": rotation, "checker": list(check_implementation(data, output))}
            audits.append(row)
            print(mode, row, flush=True)
            if not row["checker"][0]:
                break
        timing = paired(public, mode) if len(audits) == 10 and all(row["checker"][0] for row in audits) else None
        result["modes"][mode] = {"audits": audits, "parent_timing": timing}
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
