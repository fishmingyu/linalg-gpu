"""Independent regression for the E854 temporary integrated candidate."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CANDIDATE = Path(
    os.environ.get(
        "E854_SUBMISSION", "/tmp/e854_integration/submission.py"
    )
)
EXPECTED_HASH = "d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8"
OUTPUT = ROOT / "results/e854_integration_regression_d7692a21.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(CANDIDATE) != EXPECTED_HASH:
    raise RuntimeError(f"candidate hash mismatch: {digest(CANDIDATE)}")
spec = importlib.util.spec_from_file_location("e854_integrated_submission", CANDIDATE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import E854 candidate")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


def lapack_matrix(declared: int):
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def audit(data):
    original_safe = sub._lapack_even_safe_solver
    original_eigh = torch.linalg.eigh
    safe_reruns = []
    exact_fallbacks = []

    @functools.wraps(original_safe)
    def safe(value, *args, **kwargs):
        safe_reruns.append(list(value.shape))
        return original_safe(value, *args, **kwargs)

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 512:
            exact_fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    sub._lapack_even_safe_solver = safe
    torch.linalg.eigh = eigh
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._lapack_even_safe_solver = original_safe
        torch.linalg.eigh = original_eigh
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
        "safe_reruns": safe_reruns,
        "exact_fallbacks": exact_fallbacks,
    }


@torch.no_grad()
def main():
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    rows = []
    for rotation in (0, 17, 5907, 99173, 20260703, 314159, 675891):
        declared = 780001 if rotation == 0 else _combine(780001, rotation)
        data = lapack_matrix(declared)
        rows.append({"rotation": rotation, **audit(data)})
        del data
    rankdef = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    rankdef_output = sub.custom_kernel(rankdef)
    rankdef_check = list(check_implementation(rankdef, rankdef_output))
    result = {
        "experiment": "E854 independently imported integrated regression",
        "candidate": str(CANDIDATE),
        "candidate_hash": digest(CANDIDATE),
        "device": {"name": props.name, "uuid": str(props.uuid)},
        "lapack_base_and_rotations": rows,
        "rankdef_nonactivation_checker": rankdef_check,
        "decision": (
            "PASS"
            if all(
                row["checker"][0]
                and row["finite"]
                and not row["safe_reruns"]
                and not row["exact_fallbacks"]
                for row in rows
            )
            and rankdef_check[0]
            else "FAIL"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
