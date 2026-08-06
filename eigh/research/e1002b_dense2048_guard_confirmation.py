"""E1002b: confirm mm4+Newton with the tightened existing orth guard."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import research.e1002b_dense2048_mm4_broad_audit as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1002b_dense2048_guard_confirmation_e33fa851.json"
THRESHOLD = 0.00064


def checkpoint(result):
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main():
    digest = hashlib.sha256(Path(base.sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"frozen source drift: {digest}")
    base.ORTH_THRESHOLD = THRESHOLD
    cases = [("actual", "actual", {}, lambda: base.matrix_for())]
    cases += [
        (f"standard_rotation_{r}", "standard", {"rotation": r}, lambda r=r: base.matrix_for(r))
        for r in base.STANDARD_ROTATIONS
    ]
    cases += [
        (f"extra_rotation_{r}", "extra", {"rotation": r}, lambda r=r: base.matrix_for(r))
        for r in base.EXTRA_ROTATIONS
    ]
    cases += [
        (
            f"secret_{seed}_{sign:+d}x2^{exponent}", "secret",
            {"declared_seed": seed, "scale_power_of_two": exponent, "scale_sign": sign},
            lambda seed=seed, exponent=exponent, sign=sign: base.scaled_secret(seed, exponent, sign),
        )
        for seed, exponent, sign in base.SECRET_CASES
    ]
    cases += [
        (
            f"seed143_scale_2^{exponent}", "scale_sweep",
            {"declared_seed": 101, "actual_seed": 143, "scale_power_of_two": exponent},
            lambda exponent=exponent: base.scaled_secret(101, exponent, 1),
        )
        for exponent in range(-16, -26, -1)
    ]
    result = {
        "experiment": "E1002b mm4+Newton tightened guard confirmation",
        "source_sha256": digest,
        "threshold": THRESHOLD,
        "threshold_in_fp32_eps": THRESHOLD / torch.finfo(torch.float32).eps,
        "threshold_in_sqrt_fp32_eps": THRESHOLD / torch.finfo(torch.float32).eps**0.5,
        "cases": [],
        "summary": None,
    }
    for label, group, metadata, factory in cases:
        data = factory()
        arm = base.run_arm(data, "mm4_newton")
        guard = arm["guard"]
        exact_rows = (
            guard["exact"]["rows"] if guard["activated"]
            else arm["outside_exact_n2048"]["rows"]
        )
        row = {
            "label": label, "group": group, **metadata,
            "checker": arm["checker"], "finite": arm["finite"],
            "exact_n2048_rows": exact_rows,
            "guard_activated": guard["activated"],
            "scores": guard.get("scores"),
        }
        result["cases"].append(row)
        print(label, "pass", row["checker"]["passed"], "exact", exact_rows, flush=True)
        del data
        torch.cuda.empty_cache()
        checkpoint(result)
    broad = [row for row in result["cases"] if row["group"] in ("standard", "extra", "secret")]
    normal = [row for row in result["cases"] if row["group"] in ("actual", "standard")]
    result["summary"] = {
        "cases": len(result["cases"]),
        "checker_passes": sum(row["checker"]["passed"] for row in result["cases"]),
        "failed": [row["label"] for row in result["cases"] if not row["checker"]["passed"]],
        "broad_26_checker_passes": sum(row["checker"]["passed"] for row in broad),
        "broad_26_all_pass": len(broad) == 26 and all(row["checker"]["passed"] for row in broad),
        "normal_benchmark_and_standard_zero_fallback": all(row["exact_n2048_rows"] == 0 for row in normal),
        "normal_exact_rows": {row["label"]: row["exact_n2048_rows"] for row in normal},
        "scale_sweep_exact_rows": {
            str(row["scale_power_of_two"]): row["exact_n2048_rows"]
            for row in result["cases"] if row["group"] == "scale_sweep"
        },
    }
    checkpoint(result)
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
