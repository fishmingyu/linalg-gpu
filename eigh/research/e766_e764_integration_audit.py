"""Post-integration audit for E764 on production SHA02329dcc."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
RESULT = ROOT / "results/e766_e764_integration_audit.json"
DECLARED = 780001
ROTATIONS = (
    17, 5907, 99173, 20260703,
    1, 2, 3, 5, 7, 11, 13, 31, 42, 127, 257, 1021,
    7919, 65536, 104729, 271828,
)
CURRENT_FAST = sub._lapack_even_fast_solver
CURRENT_MANUAL = sub.lapack_even_manual
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_old_manual():
    source = inspect.getsource(CURRENT_MANUAL).replace(
        "def lapack_even_manual(", "def e766_old_lapack_even_manual(", 1
    )
    start = source.index("    if n == 512 and repair_rank == 96:\n")
    end = source.index("    if repair_rank == 96:\n", start)
    old = '''    offdiag = projected - torch.diag_embed(values)
    row_energy = offdiag.square().sum(dim=-1)
    top = row_energy.topk(repair_rank, dim=-1)
    top_values = top.values
    indices = top.indices
    gather = indices[:, None, :].expand(-1, n, -1)
    selected = q.gather(2, gather)
    rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
    local = rows.gather(
        2, indices[:, None, :].expand(-1, repair_rank, -1)
    )
'''
    namespace = dict(sub.__dict__)
    exec(source[:start] + old + source[end:], namespace)
    return namespace["e766_old_lapack_even_manual"]


def build_old_fast(manual):
    source = inspect.getsource(CURRENT_FAST).replace(
        "def _lapack_even_fast_solver(", "def e766_old_fast(", 1
    )
    namespace = dict(sub.__dict__)
    namespace["lapack_even_manual"] = manual
    exec(source, namespace)
    return namespace["e766_old_fast"]


OLD_FAST = build_old_fast(build_old_manual())


def matrix_for(rotation=None):
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def row_keys(matrix: torch.Tensor):
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@contextlib.contextmanager
def patched_fast(fast):
    original = sub._lapack_even_fast_solver
    sub._lapack_even_fast_solver = fast
    try:
        yield
    finally:
        sub._lapack_even_fast_solver = original


@torch.no_grad()
def parent(data: torch.Tensor, fast):
    with patched_fast(fast):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit(data: torch.Tensor, fast) -> dict:
    keys = row_keys(data)
    index = {key: position for position, key in enumerate(keys)}
    _, _, risk = fast(data, return_risk=True)
    risk_top16 = sorted(int(x) for x in risk[:, 1].topk(16).indices.cpu())
    hard_keys = []
    cert_keys = []

    def safe(local):
        hard_keys.extend(row_keys(local))
        return ORIGINAL_SAFE(local)

    def eigh(local, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (512, 512):
            cert_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    sub._lapack_even_safe_solver = safe
    torch.linalg.eigh = eigh
    try:
        output = parent(data, fast)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    good, message = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
    )
    return {
        "checker": [bool(good), message],
        "finite": finite,
        "risk_top16": risk_top16,
        "hard": sorted({index[key] for key in hard_keys}),
        "certificate": sorted({index[key] for key in cert_keys}),
    }


def elapsed(data: torch.Tensor, fast) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = parent(data, fast)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(data: torch.Tensor, pairs=20) -> dict:
    parent(data, OLD_FAST)
    parent(data, CURRENT_FAST)
    torch.cuda.synchronize()
    old, current, savings = [], [], []
    for pair in range(pairs):
        order = ((OLD_FAST, "old"), (CURRENT_FAST, "current"))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for fast, name in order:
            local[name] = elapsed(data, fast)
        old.append(local["old"])
        current.append(local["current"])
        savings.append(local["old"] - local["current"])
    return {
        "old_median_ms": statistics.median(old),
        "current_median_ms": statistics.median(current),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "old_samples_ms": old,
        "current_samples_ms": current,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current_stream = int(torch.cuda.current_stream().cuda_stream)
    default_stream = int(torch.cuda.default_stream().cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default stream required")
    rows = []
    actual = None
    for rotation in (None, *ROTATIONS):
        data = matrix_for(rotation)
        old = audit(data, OLD_FAST)
        current = audit(data, CURRENT_FAST)
        parity = {
            name: old[name] == current[name]
            for name in ("risk_top16", "hard", "certificate")
        }
        checker_no_regression = bool(
            current["checker"][0] or not old["checker"][0]
        )
        safe = bool(
            checker_no_regression
            and current["finite"]
            and all(parity.values())
        )
        rows.append(
            {
                "rotation": rotation,
                "old": old,
                "current": current,
                "mask_parity": parity,
                "checker_no_regression": checker_no_regression,
                "safe": safe,
            }
        )
        print(rotation, safe, current["checker"], parity, flush=True)
        if rotation is None:
            actual = data
    assert actual is not None
    result = {
        "experiment": "E764 post-integration audit",
        "source_hash": EXPECTED_HASH,
        "stream": {"current": current_stream, "default": default_stream},
        "rows": rows,
        "all_21_no_checker_or_mask_regression": all(
            row["safe"] for row in rows
        ),
        "parent20": paired(actual),
        "source_hash_after": source_hash(),
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
