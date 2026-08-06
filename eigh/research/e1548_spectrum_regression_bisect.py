"""E1548: bisect extra mixed-spectrum seeds across E1529/E1538/E1540."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import torch

from reference import check_implementation
from research.e1544_mixed512_lowrank_residual_scores import mixed


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1548_spectrum_regression_bisect.json"
SOURCES = {
    "e1529": ROOT / "research/baselines/e1529/submission.py",
    "e1538": ROOT / "research/baselines/e1538/submission.py",
    "e1540": ROOT / "submission.py",
}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def audited(module, data):
    calls = []
    original = torch.linalg.eigh

    def tracked(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 512:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = tracked
    try:
        output = module.custom_kernel(data.clone())
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


@torch.no_grad()
def main():
    modules = {name: load(f"e1548_{name}", path) for name, path in SOURCES.items()}
    result = {
        "experiment": "E1548 mixed spectrum regression bisect",
        "sources": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name, path in SOURCES.items()},
        "rotations": [],
    }
    for rotation in (999, 42, 123, 1729, 65537, 675891, 8675309):
        data = mixed(rotation)
        outputs = {}
        row = {"rotation": rotation, "versions": {}}
        for name, module in modules.items():
            output, calls = audited(module, data)
            outputs[name] = output
            row["versions"][name] = {
                "checker": list(check_implementation(data, output)),
                "exact_calls": calls,
            }
        row["diffs"] = {
            name: {
                "q_max_abs_vs_e1529": float((outputs["e1529"][0] - output[0]).abs().amax()),
                "l_max_abs_vs_e1529": float((outputs["e1529"][1] - output[1]).abs().amax()),
            }
            for name, output in outputs.items()
        }
        result["rotations"].append(row)
        print(json.dumps(row), flush=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
