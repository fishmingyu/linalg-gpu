"""E1001b: broad robustness audit of E997e quintic6_high.

This is a read-only candidate audit against a locked submission.  It checks
standard and extended seed rotations plus independently generated, globally
scaled dense-cond1 inputs.  Every case records hard-checker margin, exact
n2048 fallback rows, candidate activation, and non-finite output state.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import traceback

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8587238fe657d667b9e51467516fd6c2a38706a6cae3080309b3d44b566e0b58"
OUTPUT = ROOT / "results/e1001b_dense2048_quintic6_robustness_8587238f.json"
VARIANT = "quintic6_high"

STANDARD_ROTATIONS = (99173, 20260703)
EXTRA_ROTATIONS = (
    3,
    42,
    123,
    1729,
    271828,
    314159,
    8675309,
    2,
    7,
    15,
    99991,
    104729,
)

# Global scaling preserves the dense-cond1 matrix structure while exercising
# the scale normalization over a 2^48 dynamic range.  Alternating signs also
# checks that the split remains valid after reversing the spectrum.
SECRET_CASES = (
    (101, -24, 1),
    (211, -16, -1),
    (307, -8, 1),
    (401, -4, -1),
    (503, -2, 1),
    (601, 0, -1),
    (701, 2, 1),
    (809, 4, -1),
    (907, 8, 1),
    (1009, 12, -1),
    (2027, 16, 1),
    (4093, 24, -1),
)

METRIC_PATTERN = re.compile(
    r"scaled_eigen_residual=(?P<eigen>[0-9.eE+-]+); "
    r"scaled_reconstruction_residual=(?P<reconstruction>[0-9.eE+-]+); "
    r"scaled_diagonalization_residual=(?P<diagonalization>[0-9.eE+-]+); "
    r"scaled_orthogonality_residual=(?P<orthogonality>[0-9.eE+-]+)"
)
FAILED_SCALED_PATTERN = re.compile(r"scaled=(?P<scaled>[0-9.eE+-]+)")


def source_digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def parse_checker(checker: tuple[bool, str]) -> dict:
    passed, message = checker
    parsed = {
        "passed": bool(passed),
        "message": message,
        "metrics": None,
        "gate_margin": None,
    }
    match = METRIC_PATTERN.search(message)
    if match is not None:
        metrics = {key: float(value) for key, value in match.groupdict().items()}
        margins = {
            "eigen": 200.0 / metrics["eigen"],
            "reconstruction": 400.0 / metrics["reconstruction"],
            "orthogonality": 100.0 / metrics["orthogonality"],
        }
        parsed["metrics"] = metrics
        parsed["gate_margin"] = {
            **margins,
            "minimum": min(margins.values()),
        }
    else:
        failed = FAILED_SCALED_PATTERN.search(message)
        if failed is not None:
            parsed["failed_scaled_residual"] = float(failed.group("scaled"))
    return parsed


def output_finite(output) -> dict:
    if not isinstance(output, tuple) or len(output) != 2:
        return {"q": False, "values": False, "all": False}
    q, values = output
    q_finite = bool(torch.isfinite(q).all().item())
    values_finite = bool(torch.isfinite(values).all().item())
    return {
        "q": q_finite,
        "values": values_finite,
        "all": q_finite and values_finite,
    }


@torch.no_grad()
def candidate_call(data: torch.Tensor):
    original_invsqrt = sub._e1001_late_high_invsqrt_cqr
    original_eigh = torch.linalg.eigh
    activation = {"calls": 0, "rows": 0}
    exact = {"calls": 0, "rows": 0}

    def counted_invsqrt(value: torch.Tensor):
        activation["calls"] += 1
        activation["rows"] += int(value.shape[0])
        return original_invsqrt(value)

    def counted_eigh(value: torch.Tensor, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return original_eigh(value, *args, **kwargs)

    sub._e1001_late_high_invsqrt_cqr = counted_invsqrt
    torch.linalg.eigh = counted_eigh
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e1001_late_high_invsqrt_cqr = original_invsqrt
        torch.linalg.eigh = original_eigh
    return output, exact, activation


@torch.no_grad()
def audit_case(label: str, data: torch.Tensor, metadata: dict) -> dict:
    row = {
        "label": label,
        **metadata,
        "input_finite": bool(torch.isfinite(data).all().item()),
        "input_abs_max": float(data.abs().amax().item()),
        "candidate_exact_n2048": None,
        "candidate_activation": None,
        "output_finite": None,
        "checker": None,
        "passed": False,
        "exception": None,
    }
    try:
        output, candidate_exact, activation = candidate_call(data)
        row["candidate_exact_n2048"] = candidate_exact
        row["candidate_activation"] = activation
        row["output_finite"] = output_finite(output)
        checker = check_implementation(data, output)
        row["checker"] = parse_checker(checker)
        row["zero_exact_fallback"] = candidate_exact["rows"] == 0
        row["passed"] = bool(
            row["input_finite"]
            and row["output_finite"]["all"]
            and checker[0]
            and row["zero_exact_fallback"]
            and activation["calls"] == 1
            and activation["rows"] == int(data.shape[0])
        )
        del output
    except Exception as error:  # Preserve the remaining broad audit.
        row["exception"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    print(
        label,
        "passed=", row["passed"],
        "fallback=", row["candidate_exact_n2048"],
        "activation=", row["candidate_activation"],
        "margin=", None if row["checker"] is None else row["checker"]["gate_margin"],
        flush=True,
    )
    return row


def rotation_input(rotation: int) -> torch.Tensor:
    declared = _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


def secret_input(declared: int, exponent: int, sign: int) -> torch.Tensor:
    data = generate_input(
        8,
        2048,
        1,
        benchmark_input_seed(declared),
        "dense",
    )
    return data.mul_(math.ldexp(float(sign), exponent)).contiguous()


def write_checkpoint(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    observed = source_digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    result = {
        "experiment": "E1001b E997e quintic6_high broad robustness audit",
        "source_sha256": observed,
        "variant": VARIANT,
        "device": torch.cuda.get_device_name(),
        "default_queue_only": True,
        "standard_rotations": [],
        "extra_rotations": [],
        "secret_like_scaled_dense_cond1": [],
        "summary": None,
    }
    write_checkpoint(result)

    for rotation in STANDARD_ROTATIONS:
        data = rotation_input(rotation)
        result["standard_rotations"].append(
            audit_case(
                f"standard_rotation_{rotation}",
                data,
                {"rotation": rotation},
            )
        )
        del data
        write_checkpoint(result)

    for rotation in EXTRA_ROTATIONS:
        data = rotation_input(rotation)
        result["extra_rotations"].append(
            audit_case(
                f"extra_rotation_{rotation}",
                data,
                {"rotation": rotation},
            )
        )
        del data
        write_checkpoint(result)

    for declared, exponent, sign in SECRET_CASES:
        data = secret_input(declared, exponent, sign)
        result["secret_like_scaled_dense_cond1"].append(
            audit_case(
                f"secret_declared_{declared}_scale_{sign:+d}x2^{exponent}",
                data,
                {
                    "declared_seed": declared,
                    "actual_seed": benchmark_input_seed(declared),
                    "scale_sign": sign,
                    "scale_power_of_two": exponent,
                    "scale": math.ldexp(float(sign), exponent),
                },
            )
        )
        del data
        write_checkpoint(result)

    groups = (
        result["standard_rotations"],
        result["extra_rotations"],
        result["secret_like_scaled_dense_cond1"],
    )
    rows = [row for group in groups for row in group]
    parsed_margins = [
        row["checker"]["gate_margin"]["minimum"]
        for row in rows
        if row["checker"] is not None
        and row["checker"]["gate_margin"] is not None
    ]
    candidate_fallback_rows = sum(
        row["candidate_exact_n2048"]["rows"]
        for row in rows
        if row["candidate_exact_n2048"] is not None
    )
    result["summary"] = {
        "cases": len(rows),
        "passed": sum(row["passed"] for row in rows),
        "failed": [row["label"] for row in rows if not row["passed"]],
        "nonfinite_outputs": [
            row["label"]
            for row in rows
            if row["output_finite"] is not None
            and not row["output_finite"]["all"]
        ],
        "exceptions": [row["label"] for row in rows if row["exception"]],
        "candidate_exact_fallback_rows": candidate_fallback_rows,
        "minimum_checker_gate_margin": (
            min(parsed_margins) if parsed_margins else None
        ),
        "decision": (
            "ROBUSTNESS_PASS" if all(row["passed"] for row in rows)
            else "REJECT_OR_REPAIR"
        ),
    }
    write_checkpoint(result)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
