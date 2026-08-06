"""E1473: factor oversampled panels as owned rank head plus tiny QR tail."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research.e1455_analytic_root_centers import PROFILE_CODE
from research import e1462_shifted_oversampled_children as child_base
from research.e1463_child_sign_precision import child_precision
from research import e1472_oversampled_choleskyqr_oracle as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1473_block_tail_qr_oracle.json"
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_THIN = base.thin


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def block_tail_qr(matrix, config):
    # config = ("block", pre-projection passes, post-QR repairs)
    _, prepasses, repairs = config
    batch, rows, width = matrix.shape
    if (rows, width) == (1024, 528):
        head = sub.compact_wy_orthogonalize_1024x384(
            None, matrix[:, :, :512].contiguous(), complete=False,
            newton_steps=0, paired_replay="first",
        )
        rank = 512
    elif (rows, width) == (512, 264):
        head = sub._e1233_lapack_active256_thin(
            matrix[:, :, :256].contiguous()
        )
        rank = 256
    else:
        raise ValueError((rows, width))
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    tail = matrix[:, :, rank:].contiguous()
    for _ in range(prepasses):
        tail = tail - head @ (head.mT @ tail)
    tail = torch.linalg.qr(tail, mode="reduced")[0]
    for _ in range(repairs):
        tail = tail - head @ (head.mT @ tail)
        tail = torch.linalg.qr(tail, mode="reduced")[0]
    torch.set_float32_matmul_precision(previous)
    return torch.cat((head, tail), dim=-1)


def thin(matrix, config):
    if config == "system":
        return torch.linalg.qr(matrix, mode="reduced")[0]
    if isinstance(config, tuple) and config[0] == "block":
        return block_tail_qr(matrix, config)
    raise ValueError(config)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    random_mask = torch.tensor(
        [profile == "band" for profile in profiles],
        device=exact.device, dtype=torch.bool,
    )
    parent_codes = torch.tensor(
        [PROFILE_CODE[profile] for profile in profiles],
        device=exact.device, dtype=torch.int64,
    )
    b11, b21, b22 = (("block", 1, 0), ("block", 2, 0),
                      ("block", 2, 1))
    configs = [
        (b11, "system"), (b21, "system"), (b22, "system"),
        ("system", b11), ("system", b21), ("system", b22),
        (b11, b11), (b21, b21), (b22, b22),
        (b21, b22), (b22, b21),
    ]
    rows = []
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    base.thin = thin
    try:
        for root_config, child_config in configs:
            root = base.build_root(root_config)
            child = base.build_child(child_config)
            try:
                output = base.run(
                    exact, root, child, random_mask, parent_codes
                )
                whole = list(check_implementation(exact, output))
                groups = []
                for profile in sorted(set(profiles)):
                    indices = torch.tensor(
                        [i for i, value in enumerate(profiles)
                         if value == profile], device=exact.device,
                    )
                    groups.append({
                        "profile": profile,
                        "checker": list(check_implementation(
                            exact.index_select(0, indices),
                            (output[0].index_select(0, indices),
                             output[1].index_select(0, indices)),
                        )),
                    })
                del output
                samples = [elapsed(lambda: base.run(
                    exact, root, child, random_mask, parent_codes
                )) for _ in range(3)] if whole[0] else []
                error = None
            except Exception as caught:
                torch.cuda.synchronize()
                whole, groups, samples, error = (
                    [False, "exception"], [], [], repr(caught)
                )
            row = {
                "root_thin": root_config,
                "child_thin": child_config,
                "whole_checker": whole,
                "profile_checks": groups,
                "samples_ms": samples,
                "median_ms": statistics.median(samples) if samples else None,
                "error": error,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    finally:
        base.thin = ORIGINAL_THIN
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1473 owned-head plus tiny-tail QR",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
