"""E1123: remove two scalar-owner barriers from each B32 tile update."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e1068_b32_diamond_frontier as source_tools
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"
OUTPUT = ROOT / "results/e1123_b32_redundant_scalar_reduce.json"
NAME = "e1123_b32_redundant_scalar_reduce"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def _replace_owned_scalar(source, begin, scalar_name, vector_name):
    start = source.index("            if (local_warp == 0) {", begin)
    end_line = f"            const float {scalar_name} = scalar[subgroup];"
    end = source.index(end_line, start) + len(end_line)
    if vector_name == "projection":
        body = f"""            float projection = 0.0f;
            if (lane < length) {{
                projection += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }}
            if (lane + 32 < length) {{
                projection += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }}
            projection = warp_sum(projection);
            const float {scalar_name} = __shfl_sync(
                0xffffffffu, projection, 0);"""
    else:
        body = f"""            float cross = 0.0f;
            if (lane < length) {{
                cross += vectors[block][lane]
                    * right_projection[subgroup][lane];
            }}
            if (lane + 32 < length) {{
                cross += vectors[block][lane + 32]
                    * right_projection[subgroup][lane + 32];
            }}
            cross = warp_sum(cross);
            const float {scalar_name} = __shfl_sync(
                0xffffffffu, cross, 0);"""
    return source[:start] + body + source[end:]


def candidate_source():
    source, old_name = source_tools.production_source()
    source = source.replace(old_name, NAME, 1)
    begin = source.index("        const int full_groups =")
    source = _replace_owned_scalar(
        source, begin, "diagonal_scalar", "projection"
    )
    cross_begin = source.index("// Both projections", begin)
    source = _replace_owned_scalar(source, cross_begin, "cross_scalar", "cross")
    return source


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    parent_timing = None
    if (
        equality["matrix"]
        and equality["reflectors"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.10
    ):
        parent_timing = harness.paired(
            lambda: parent(matrix, False),
            lambda: parent(matrix, True),
            20,
        )
    result = {
        "experiment": "E1123 B32 redundant scalar reduction",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
