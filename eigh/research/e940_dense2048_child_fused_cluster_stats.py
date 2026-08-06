"""E940: fuse E939's two 3x3 quadratures into the cluster root CTA."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import hashlib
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
from research import e939_dense2048_child_cluster_lanczos as e939
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
ORIGINAL = sub.stochastic_lanczos_stats
ROTATIONS = e939.ROTATIONS
NAME = "e940_n1024_cluster4_fused_two_probe_lanczos3"


def build_source():
    source = e939.SOURCE.replace(e939.NAME, NAME, 1)
    old_signature = '''    const float* __restrict__ matrix,
    float* __restrict__ diagonal_out,
    float* __restrict__ off_out) {'''
    new_signature = '''    const float* __restrict__ matrix,
    float* __restrict__ median_out,
    float* __restrict__ lower_out,
    float* __restrict__ upper_out) {'''
    if source.count(old_signature) != 1:
        raise RuntimeError("E939 signature anchor changed")
    source = source.replace(old_signature, new_signature, 1)
    old_output = '''  if (rank == 0 && tid < 6) {
    const int probe = tid / 3;
    const int index = tid - probe * 3;
    diagonal_out[(batch * 2 + probe) * 3 + index] = root_diagonal[probe][index];
  }
  if (rank == 0 && tid < 4) {
    const int probe = tid / 2;
    const int index = tid - probe * 2;
    off_out[(batch * 2 + probe) * 2 + index] = root_off[probe][index];
  }
}'''
    new_output = r'''  if (rank == 0 && tid == 0) {
    float nodes[6];
    float weights[6];
    #pragma unroll
    for (int probe = 0; probe < 2; ++probe) {
      const float a = root_diagonal[probe][0];
      const float d = root_diagonal[probe][1];
      const float f = root_diagonal[probe][2];
      const float b = root_off[probe][0];
      const float ee = root_off[probe][1];
      const float q = (a + d + f) * (1.0f / 3.0f);
      const float aa = a - q;
      const float dd = d - q;
      const float ff = f - q;
      const float p = sqrtf(fmaxf(
          (aa * aa + dd * dd + ff * ff + 2.0f * (b * b + ee * ee))
              * (1.0f / 6.0f), 1.0e-30f));
      const float ia = aa / p;
      const float id = dd / p;
      const float iff = ff / p;
      const float ib = b / p;
      const float ie = ee / p;
      const float determinant = ia * (id * iff - ie * ie) - ib * ib * iff;
      const float r = fminf(1.0f, fmaxf(-1.0f, 0.5f * determinant));
      const float phi = acosf(r) * (1.0f / 3.0f);
      const float maximum = q + 2.0f * p * cosf(phi);
      const float minimum = q + 2.0f * p * cosf(phi + 2.0943951023931953f);
      const float middle = 3.0f * q - minimum - maximum;
      const int base = 3 * probe;
      nodes[base + 0] = minimum;
      nodes[base + 1] = middle;
      nodes[base + 2] = maximum;
      float local_weights[3];
      #pragma unroll
      for (int index = 0; index < 3; ++index) {
        const float lambda = nodes[base + index];
        const float other0 = nodes[base + ((index + 1) % 3)];
        const float other1 = nodes[base + ((index + 2) % 3)];
        const float numerator = (lambda - d) * (lambda - f) - ee * ee;
        const float denominator = (lambda - other0) * (lambda - other1);
        local_weights[index] = fmaxf(numerator / denominator, 0.0f);
      }
      const float inverse_weight = 0.5f / fmaxf(
          local_weights[0] + local_weights[1] + local_weights[2], 1.0e-20f);
      weights[base + 0] = local_weights[0] * inverse_weight;
      weights[base + 1] = local_weights[1] * inverse_weight;
      weights[base + 2] = local_weights[2] * inverse_weight;
    }
    // Six-element insertion sort carries the quadrature weights.
    #pragma unroll
    for (int index = 1; index < 6; ++index) {
      const float node = nodes[index];
      const float weight = weights[index];
      int position = index;
      while (position > 0 && nodes[position - 1] > node) {
        nodes[position] = nodes[position - 1];
        weights[position] = weights[position - 1];
        --position;
      }
      nodes[position] = node;
      weights[position] = weight;
    }
    float cumulative = 0.0f;
    float median = nodes[5];
    #pragma unroll
    for (int index = 0; index < 6; ++index) {
      cumulative += weights[index];
      if (cumulative >= 0.5f) {
        median = nodes[index];
        break;
      }
    }
    median_out[batch] = median;
    lower_out[batch] = nodes[0];
    upper_out[batch] = nodes[5];
  }
}'''
    if source.count(old_output) != 1:
        raise RuntimeError("E939 output anchor changed")
    return source.replace(old_output, new_output, 1)


SOURCE = build_source()


@cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 1024 or steps != 3 or probes != 2:
        return ORIGINAL(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, median, lower, upper),
    )
    return median, lower, upper


@contextmanager
def patched(candidate: bool):
    sub.stochastic_lanczos_stats = fused_stats if candidate else ORIGINAL
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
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


def paired(functions, pairs=24):
    names = tuple(functions)
    samples = {name: [] for name in names}
    savings = []
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local[names[0]] - local[names[1]])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    captured = []

    def capture(matrix, **kwargs):
        if matrix.shape[-1] == 1024 and not captured:
            captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, **kwargs)

    sub.stochastic_lanczos_stats = capture
    try:
        sub.custom_kernel(actual)
        torch.cuda.synchronize()
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL
    child = captured[0]
    baseline_stats = ORIGINAL(child, steps=3, probes=2)
    candidate_stats = fused_stats(child)
    torch.cuda.synchronize()
    stats_delta = {
        name: float((candidate_stats[index] - baseline_stats[index]).abs().max())
        for index, name in enumerate(("median", "lower", "upper"))
    }

    checks = []
    for rotation in (None, *ROTATIONS):
        declared = 224466 if rotation is None else _combine(224466, rotation)
        data = generate_input(
            8, 2048, 1, benchmark_input_seed(declared), "dense"
        )
        output = parent(data, True)
        torch.cuda.synchronize()
        checks.append(
            {
                "rotation": rotation,
                "checker": list(check_implementation(data, output)),
            }
        )
        if not checks[-1]["checker"][0]:
            break

    ORIGINAL(child, steps=3, probes=2)
    fused_stats(child)
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    isolated = paired(
        {
            "baseline": lambda: ORIGINAL(child, steps=3, probes=2),
            "candidate": lambda: fused_stats(child),
        }
    )
    parent_timing = paired(
        {
            "baseline": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        }
    )
    result = {
        "experiment": "E940 dense2048 fused child cluster4 Lanczos3 stats",
        "submission_sha256": digest,
        "stats_max_abs_delta": stats_delta,
        "checks": checks,
        "all_safe": len(checks) == len(ROTATIONS) + 1 and all(
            row["checker"][0] for row in checks
        ),
        "isolated_timing": isolated,
        "parent_timing": parent_timing,
    }
    path = ROOT / f"results/e940_dense2048_child_fused_cluster_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
