"""E1243: reuse routed matrix scale and fused certificate in mixed dense17.

The n1024 router already computes the exact matrix L1 scale for every row.
Production discards it after packing the mixed routes, so dense17's output
certificate scans all input entries again.  This experiment compares scale
reuse alone and scale reuse plus E1242's identical fused reduction (99 fixed
columns for the non-pure dense specialist).
"""

from contextlib import contextmanager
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
EXPECTED = "d9ddb58511f70fcf7d748c6dc57ea6215e79fe01e6a0b6926da03207bbf7cd4c"
OUTPUT = ROOT / "results/e1243_mixed1024_dense_certificate_scale.json"
ORIGINAL_PARTITION = sub._mixed_1024_repeated_partitioned
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
MIXED_WINDOWS = (
    (1, 4, -16, 17),
    (1, 2, -16, 17),
    (3, 4, -16, 17),
)
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def build_partition():
    source = inspect.getsource(ORIGINAL_PARTITION).replace(
        "def _mixed_1024_repeated_partitioned (",
        "def e1243_partition (",
        1,
    )
    pack = "    packed =data .index_select (0 ,order )\n"
    pack_new = pack + "    packed_stats =stats .index_select (0 ,order )\n"
    call = "            dense_output =_dense_1024_specialized (dense_input ,low_precision_sign =True )\n"
    call_new = "            dense_output =_dense_1024_specialized (dense_input ,low_precision_sign =True ,matrix_scale =packed_stats [:counts [0 ],4 ],)\n"
    if source.count(pack) != 1 or source.count(call) != 1:
        raise RuntimeError("mixed1024 partition anchors changed")
    source = source.replace(pack, pack_new, 1).replace(call, call_new, 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e1243_partition"]


CANDIDATE_PARTITION = build_partition()


def fused_certificate(
    data,
    vectors,
    values,
    windows=(),
    *,
    adaptive_gap_count=0,
    eigen_margin=0.975,
    residual_probe_count=0,
    residual_probe_threshold=0.0,
    matrix_scale=None,
):
    if (
        data.shape[-1] == 1024
        and windows == MIXED_WINDOWS
        and adaptive_gap_count == 0
        and eigen_margin == 0.975
        and residual_probe_count == 0
        and residual_probe_threshold == 0.0
        and matrix_scale is not None
    ):
        return sub._e1242_certify_dense1024_output(
            data, vectors, values, windows, matrix_scale
        )
    return ORIGINAL_CERTIFICATE(
        data,
        vectors,
        values,
        windows,
        adaptive_gap_count=adaptive_gap_count,
        eigen_margin=eigen_margin,
        residual_probe_count=residual_probe_count,
        residual_probe_threshold=residual_probe_threshold,
        matrix_scale=matrix_scale,
    )


@contextmanager
def patched(mode):
    sub._mixed_1024_repeated_partitioned = (
        ORIGINAL_PARTITION if mode == "production" else CANDIDATE_PARTITION
    )
    sub._certify_eigh_output = (
        fused_certificate if mode == "fused99" else ORIGINAL_CERTIFICATE
    )
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL_PARTITION
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


def matrix(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    modes = ("production", "scale", "fused99")
    for mode in modes:
        parent(data, mode)
    torch.cuda.synchronize()
    samples = {mode: [] for mode in modes}
    savings = {mode: [] for mode in modes[1:]}
    for index in range(pairs):
        order = modes if index & 1 == 0 else tuple(reversed(modes))
        local = {}
        for mode in order:
            local[mode] = elapsed(lambda mode=mode: parent(data, mode))
            samples[mode].append(local[mode])
        for mode in modes[1:]:
            savings[mode].append(local["production"] - local[mode])
    return {
        "pairs": pairs,
        "median_ms": {
            mode: statistics.median(values) for mode, values in samples.items()
        },
        "median_paired_saving_ms": {
            mode: statistics.median(values) for mode, values in savings.items()
        },
        "wins": {
            mode: sum(value > 0 for value in values)
            for mode, values in savings.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    outputs = {mode: parent(data, mode) for mode in ("production", "scale", "fused99")}
    equivalence = {
        mode: {
            "q_max_abs": float((outputs["production"][0] - outputs[mode][0]).abs().amax()),
            "l_max_abs": float((outputs["production"][1] - outputs[mode][1]).abs().amax()),
            "checker": list(check_implementation(data, outputs[mode])),
        }
        for mode in ("scale", "fused99")
    }
    timing = paired(data)
    best = max(
        ("scale", "fused99"),
        key=lambda mode: timing["median_paired_saving_ms"][mode],
    )
    rotations = []
    decision = "NO_GO"
    if (
        equivalence[best]["checker"][0]
        and equivalence[best]["q_max_abs"] == 0.0
        and equivalence[best]["l_max_abs"] == 0.0
        and timing["median_paired_saving_ms"][best] >= 0.08
    ):
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            production = parent(rotated, "production")
            output = parent(rotated, best)
            check = list(check_implementation(rotated, output))
            bitwise = bool(
                torch.equal(production[0], output[0])
                and torch.equal(production[1], output[1])
            )
            rotations.append(
                {"rotation": rotation, "checker": check, "bitwise": bitwise}
            )
            if not check[0] or not bitwise:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1243 mixed1024 dense17 scale/fused99 certificate",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "timing": timing,
        "selected_mode": best,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
