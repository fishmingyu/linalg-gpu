"""E954: replace spectrum52's 19 cubic sign steps by 9 quintics + 1 cubic."""

from __future__ import annotations

from contextlib import contextmanager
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4"
RESULT = ROOT / "results/e954_mixed512_spectrum_quintic_c7652c13.json"
ROTATIONS = (
    1, 2, 3, 17, 42, 123, 999, 1729, 5907, 65537, 99173,
    314159, 675891, 20260703, 8675309,
)


def build_candidate():
    source = inspect.getsource(sub._e484_mixed_spectrum_pre)
    source = source.replace(
        "def _e484_mixed_spectrum_pre(",
        "def _e954_mixed_spectrum_pre(",
        1,
    )
    old = '''        # Nineteen FP16 sign steps are sufficient after the deterministic
        # spectral normalization.  Broad mixed-seed rotations retain a wide
        # residual margin; the twentieth step only repeats the converged map.
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )
'''
    new = '''        # Nine stable odd quintics plus one cubic exceed the small-signal
        # gain of nineteen cubics while deleting nine dependency GEMMs.
        for _ in range(9):
            sign = _quintic_sign_corrected_step(sign)
        square = sign @ sign
        sign = torch.baddbmm(
            sign, sign, square, beta=1.5, alpha=-0.5
        )
'''
    if source.count(old) != 1:
        raise RuntimeError("spectrum sign anchor changed")
    namespace = dict(sub.__dict__)
    source = source.replace(old, new, 1)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e954_mixed_spectrum_pre"]


ORIGINAL = sub._e484_mixed_spectrum_pre
CANDIDATE = build_candidate()
ORIGINAL_EIGH = torch.linalg.eigh


@contextmanager
def patched(candidate, calls=None):
    sub._e484_mixed_spectrum_pre = CANDIDATE if candidate else ORIGINAL
    if calls is not None:
        def wrapped(matrix, *args, **kwargs):
            calls.append(list(matrix.shape))
            return ORIGINAL_EIGH(matrix, *args, **kwargs)
        torch.linalg.eigh = wrapped
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL
        torch.linalg.eigh = ORIGINAL_EIGH


def parent(data, candidate, calls=None):
    with patched(candidate, calls):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs=24):
    samples = {"baseline": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            local[name] = elapsed(lambda c=candidate: parent(data, c))
            samples[name].append(local[name])
        savings.append(local["baseline"] - local["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for rotation in (None, *ROTATIONS):
        declared = 770001 if rotation is None else _combine(770001, rotation)
        data = generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
        calls = []
        output = parent(data, True, calls)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        large = [shape for shape in calls if shape[-1] == 512]
        rows.append(
            {"rotation": rotation, "candidate_checker": check,
             "large_fallbacks": large}
        )
        print(
            f"rotation={rotation} pass={check[0]} large={large}", flush=True
        )
        if not check[0]:
            break

    actual = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    timing = paired(actual)
    result = {
        "experiment": "E954 mixed512 spectrum 9 quintic + 1 cubic schedule",
        "submission_sha256": digest,
        "gain": {"baseline": 1.5**19, "candidate": 2.3**9 * 1.5},
        "gemm_count": {"baseline": 38, "candidate": 29},
        "rows": rows,
        "all_candidate_safe": len(rows) == len(ROTATIONS) + 1 and all(
            row["candidate_checker"][0] for row in rows
        ),
        "timing": timing,
        "submission_modified": False,
    }
    RESULT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
