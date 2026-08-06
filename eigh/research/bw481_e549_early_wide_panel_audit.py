"""A/B audit of E549's early-wide coalesced panel staging.

Both variants are derived from the frozen production source but append unique
wrapper symbols and use independent NVRTC image keys.  ``staged`` retains the
current ``ROWS >= 736`` transpose-through-shared path; ``direct`` restores the
former per-warp direct global loads.  The experiment patches only the Python
panel-kernel accessor while a call is active and never edits submission.py.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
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
EXPECTED_HASH = (
    "1862646e82a51ee4fb477f88e80a951b653b6a1795d4c6f8c77e442eb1333acc"
)
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_PANEL_KERNELS = sub._panel_kernels


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission.py drift at {stage}: expected {EXPECTED_HASH}, "
            f"got {actual}"
        )


DIRECT_LOAD = r'''  for (int item = 0; item < ROW_ITEMS; ++item) {
    const int row = item * 32 + lane;
    const int col = (rank * NUM_WARPS + warp) * VEC_SIZE;
    if (row < ROWS) {
      ldg_f32<VEC_SIZE>(columns[item], input + row * N + col);
    } else {
      for (int i = 0; i < VEC_SIZE; ++i) columns[item][i] = 0.0f;
    }
  }'''


def variant_source(staged: bool) -> tuple[str, tuple[str, ...]]:
    source = sub._N1024_GAU_PANEL_SOURCE
    if not staged:
        template = source.index(
            "template <int ROWS, int COLS, int N, int VEC_SIZE>"
        )
        start = source.index(
            "  if constexpr (ROWS >= 736) {", template
        )
        end = source.index("\n\n  // from remote reflectors", start)
        source = source[:start] + DIRECT_LOAD + source[end:]
    label = "staged" if staged else "direct"
    names = []
    wrappers = []
    for active_start in range(32, 1024, 32):
        rows = 1024 - active_start
        name = f"bw481_{label}_n1024_r{rows}_b32"
        names.append(name)
        wrappers.append(
            f'''\nextern "C" __global__ __cluster_dims__(2, 1, 1)
__launch_bounds__(128, 1)
void {name}(const float* input, float* output, float* tau,
            float* v_fp32, __half* v_fp16) {{
  qr2_gau_panel_body<{rows}, 32, 1024, 4>(
      input, output, tau, v_fp32, v_fp16);
}}
'''
        )
    return source + "".join(wrappers), tuple(names)


@functools.cache
def variant_kernels(staged: bool):
    source, names = variant_source(staged)
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@contextlib.contextmanager
def panel_variant(staged: bool):
    kernels = variant_kernels(staged)

    def accessor(n: int = 1024):
        if n == 1024:
            return kernels
        return ORIGINAL_PANEL_KERNELS(n)

    sub._panel_kernels = accessor
    try:
        yield
    finally:
        sub._panel_kernels = ORIGINAL_PANEL_KERNELS


@torch.no_grad()
def stage(matrix: torch.Tensor, staged: bool):
    with panel_variant(staged):
        return sub.dense_to_band32(
            matrix, precision="tf32", save_panels=True
        )


@torch.no_grad()
def parent(matrix: torch.Tensor, staged: bool):
    with panel_variant(staged):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@torch.no_grad()
def exact_mask(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def stage_input(data: torch.Tensor):
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    return exact[~native].contiguous(), exact, native


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def strict_pairs(staged_fn, direct_fn, pairs: int, label: str):
    for function in (staged_fn, direct_fn, direct_fn, staged_fn):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"staged": [], "direct": []}
    benefits = []
    orders = []
    for pair_index in range(pairs):
        order = (
            (("staged", staged_fn), ("direct", direct_fn))
            if pair_index % 2 == 0
            else (("direct", direct_fn), ("staged", staged_fn))
        )
        local = {}
        orders.append(",".join(name for name, _ in order))
        for name, function in order:
            local[name] = timed_once(function)
            samples[name].append(local[name])
        benefit = local["direct"] - local["staged"]
        benefits.append(benefit)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"staged={local['staged']:.6f} "
            f"direct={local['direct']:.6f} "
            f"staging_benefit={benefit:+.6f}",
            flush=True,
        )
    staged_median = statistics.median(samples["staged"])
    direct_median = statistics.median(samples["direct"])
    paired_benefit = statistics.median(benefits)
    return {
        "pairs": pairs,
        "orders": orders,
        "staged_samples_ms": samples["staged"],
        "direct_samples_ms": samples["direct"],
        "paired_staging_benefits_ms": benefits,
        "staged_median_ms": staged_median,
        "direct_median_ms": direct_median,
        "paired_staging_benefit_median_ms": paired_benefit,
        "paired_staging_benefit_fraction_of_direct": (
            paired_benefit / direct_median
        ),
        "independent_staging_benefit_fraction_of_direct": (
            1.0 - staged_median / direct_median
        ),
        "staged_faster_pairs": sum(value > 0.0 for value in benefits),
    }


def tensor_difference(left: torch.Tensor, right: torch.Tensor):
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float((left - right).abs().amax().item()),
    }


@torch.no_grad()
def stage_difference(left, right):
    left_reduced, left_panels = left
    right_reduced, right_panels = right
    if len(left_panels) != len(right_panels):
        raise RuntimeError("panel counts differ")
    panel_offsets_equal = True
    v32_equal = True
    triangular_equal = True
    v32_max_abs = 0.0
    triangular_max_abs = 0.0
    for left_panel, right_panel in zip(left_panels, right_panels):
        panel_offsets_equal &= left_panel[0] == right_panel[0]
        v32_equal &= torch.equal(left_panel[1], right_panel[1])
        triangular_equal &= torch.equal(left_panel[2], right_panel[2])
        v32_max_abs = max(
            v32_max_abs,
            float((left_panel[1] - right_panel[1]).abs().amax().item()),
        )
        triangular_max_abs = max(
            triangular_max_abs,
            float((left_panel[2] - right_panel[2]).abs().amax().item()),
        )
    return {
        "reduced": tensor_difference(left_reduced, right_reduced),
        "panel_offsets_equal": panel_offsets_equal,
        "v32_bitwise_equal": v32_equal,
        "v32_max_abs": v32_max_abs,
        "triangular_bitwise_equal": triangular_equal,
        "triangular_max_abs": triangular_max_abs,
    }


@torch.no_grad()
def parent_checks(data: torch.Tensor):
    staged_output = parent(data, True)
    direct_output = parent(data, False)
    torch.cuda.synchronize()
    checks = {
        "staged": check_implementation(data, staged_output),
        "direct": check_implementation(data, direct_output),
    }
    del staged_output, direct_output
    return checks


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("not on default CUDA stream")
    props = torch.cuda.get_device_properties(device)

    actual = matrix_for(DECLARED_SEED)
    dense, exact, native = stage_input(actual)
    if dense.shape[0] != 20:
        raise RuntimeError(f"expected actual dense20, got {dense.shape[0]}")

    # Compile both independent images before entering timed work.
    variant_kernels(True)
    variant_kernels(False)
    require_hash("after_compile")

    original_stage = sub.dense_to_band32(
        dense, precision="tf32", save_panels=True
    )
    staged_stage = stage(dense, True)
    direct_stage = stage(dense, False)
    torch.cuda.synchronize()
    current_vs_unique_staged = stage_difference(
        original_stage, staged_stage
    )
    staged_vs_direct = stage_difference(staged_stage, direct_stage)
    del original_stage, staged_stage, direct_stage
    stage_timing = strict_pairs(
        lambda: stage(dense, True),
        lambda: stage(dense, False),
        STAGE_PAIRS,
        "stage",
    )
    require_hash("after_stage")

    actual_checks = parent_checks(actual)
    parent_timing = strict_pairs(
        lambda: parent(actual, True),
        lambda: parent(actual, False),
        PARENT_PAIRS,
        "parent",
    )
    require_hash("after_parent")

    rotations = []
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        data = matrix_for(declared)
        checks = parent_checks(data)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "checks": checks,
        }
        rotations.append(row)
        print(f"rotation={global_seed} checks={checks}", flush=True)
        del data
        require_hash(f"rotation_{global_seed}")

    all_checks = bool(
        all(check[0] for check in actual_checks.values())
        and all(
            all(check[0] for check in row["checks"].values())
            for row in rotations
        )
    )
    parent_gate = bool(
        parent_timing[
            "paired_staging_benefit_fraction_of_direct"
        ] >= 0.005
    )
    decision = (
        "KEEP_EARLY_WIDE_STAGING"
        if all_checks and parent_gate
        else "REVERT_EARLY_WIDE_STAGING"
    )
    result = {
        "experiment": "BW481_E549_early_wide_panel_audit",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "actual": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": benchmark_input_seed(DECLARED_SEED),
            "exact_count": int(exact.shape[0]),
            "native_band_count": int(native.sum().item()),
            "dense_reduction_count": int(dense.shape[0]),
        },
        "independent_images": {
            "staged_first_symbol": variant_source(True)[1][0],
            "direct_first_symbol": variant_source(False)[1][0],
            "distinct_symbols": True,
            "distinct_nvrtc_keys": True,
        },
        "current_vs_unique_staged": current_vs_unique_staged,
        "staged_vs_direct": staged_vs_direct,
        "stage_timing": stage_timing,
        "actual_checks": actual_checks,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "gate": {
            "parent_staging_benefit_ge_half_percent": parent_gate,
            "actual_and_four_rotations_both_variants_strict": all_checks,
            "passed": parent_gate and all_checks,
        },
        "decision": decision,
        "reversible_patch_plan": None,
    }
    if decision != "KEEP_EARLY_WIDE_STAGING":
        result["reversible_patch_plan"] = {
            "required_submission_sha256": EXPECTED_HASH,
            "scope": "only qr2_gau_panel_body input-load branch in _N1024_GAU_PANEL_SOURCE",
            "replace_begin_marker": "  if constexpr (ROWS >= 736) {",
            "replace_end_marker": "\n\n  // from remote reflectors",
            "replacement": DIRECT_LOAD,
            "unchanged": [
                "all panel wrapper shapes and launch geometry",
                "reflector generation, cross-CTA TMA, tau and V emission",
                "compact-WY T32/update/replay arithmetic",
                "mixed1024 routing, common band chase and native-band bypass",
                "default stream; no auxiliary stream",
            ],
            "reverse": "restore the frozen ROWS>=736 staged block from submission hash 1862646e",
        }
    require_hash("finish")
    print("FINAL_RESULT_JSON")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
