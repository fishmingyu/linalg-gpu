"""E1588: map large copy/materialization operators to submission callsites."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1588_hot_copy_callsite_ledger.json"
CASES = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
    "lapack_even512": (640, 512, 0, 780001, "lapack_dense_even_spectrum"),
}


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def tensor_row(value):
    if not isinstance(value, torch.Tensor):
        return None
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "numel": value.numel(),
        "contiguous": value.is_contiguous(),
    }


class CopyTrace(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.rows = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        name = str(func)
        if any(token in name for token in ("clone", "copy_", "contiguous")):
            tensors = [tensor_row(value) for value in args if isinstance(value, torch.Tensor)]
            maximum = max((row["numel"] for row in tensors), default=0)
            if maximum >= 32768:
                frames = []
                for frame in traceback.extract_stack():
                    if Path(frame.filename).resolve() == (ROOT / "submission.py").resolve():
                        frames.append({
                            "line": frame.lineno,
                            "function": frame.name,
                            "code": frame.line,
                        })
                self.rows.append({
                    "operator": name,
                    "tensors": tensors,
                    "submission_stack": frames[-6:],
                })
        return func(*args, **kwargs)


def make_data(spec):
    batch, n, cond, declared, case = spec
    return generate_input(batch, n, cond, benchmark_input_seed(declared), case)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    result = {
        "experiment": "E1588 hot copy callsite ledger",
        "submission_sha256": digest(),
        "cases": {},
    }
    for label, spec in CASES.items():
        data = make_data(spec)
        trace = CopyTrace()
        with trace:
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        checker = list(check_implementation(data, output))
        groups = Counter()
        for row in trace.rows:
            stack = row["submission_stack"]
            leaf = stack[-1] if stack else {"line": -1, "function": "unknown"}
            shape = tuple(row["tensors"][0]["shape"]) if row["tensors"] else ()
            groups[(row["operator"], leaf["line"], leaf["function"], shape)] += 1
        summary = [
            {
                "operator": key[0],
                "line": key[1],
                "function": key[2],
                "shape": list(key[3]),
                "count": count,
            }
            for key, count in groups.most_common()
        ]
        result["cases"][label] = {
            "spec": list(spec),
            "checker": checker,
            "large_copy_count": len(trace.rows),
            "summary": summary,
            "calls": trace.rows,
        }
        print(label, checker, json.dumps(summary, indent=2), flush=True)
        del data, output
        torch.cuda.empty_cache()
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
