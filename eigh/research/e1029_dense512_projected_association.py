"""Compare Q.T@A@Q associations on the real dense512 top320 basis."""

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1029_dense512_projected_association_78da4b49.json"


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record(); value = fn(); end.record(); end.synchronize()
    del value
    return float(begin.elapsed_time(end))


def paired(a, b, repeats=30):
    for fn in (a, b, b, a):
        value = fn(); del value
    rows = []
    for index in range(repeats):
        order = (("left", a), ("right", b))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(fn) for name, fn in order})
    delta = [row["left"] - row["right"] for row in rows]
    return {
        "left_median_ms": statistics.median(row["left"] for row in rows),
        "right_median_ms": statistics.median(row["right"] for row in rows),
        "right_saving_ms": statistics.median(delta),
        "right_wins": sum(value > 0 for value in delta),
        "pairs": repeats,
    }


def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    data = generate_input(640, 512, 2, benchmark_input_seed(1029), "dense")
    basis = sub.normalize_columns_((data @ data[:, :, :320]).contiguous())
    complete = sub.mixed_qr_active(basis, complete=True, module=None)
    top = complete[:, :, :320]
    left = top.mT @ data @ top
    right = top.mT @ (data @ top)
    report = {
        "experiment": "E1029 dense512 projected association",
        "submission_sha256": digest,
        "max_abs": float((left - right).abs().amax()),
        "relative_l1": float(
            (left - right).abs().sum(dim=(-2, -1)).amax()
            / left.abs().sum(dim=(-2, -1)).amin()
        ),
        "timing": paired(
            lambda: top.mT @ data @ top,
            lambda: top.mT @ (data @ top),
        ),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
