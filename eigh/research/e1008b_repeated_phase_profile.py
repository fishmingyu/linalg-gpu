"""E1008b detailed CUDA-event DAG profile for current repeated43."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1008b_repeated43_phase_profile_7417ba4a.json"


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def profiled(data: torch.Tensor):
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    groups, width, seed_width = 16, n // 16, 40
    records = []

    def phase(label, function):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        value = function()
        end.record()
        records.append((label, begin, end))
        return value

    nodes, coefficients = sub._repeated_krylov_constants(data)
    def seed_workspace():
        seed = sub._mixed_walsh_probes(
            n, seed_width, data.device
        ).expand(batch, -1, -1)
        powers = torch.empty(
            (batch, groups, n, seed_width),
            device=data.device,
            dtype=data.dtype,
        )
        powers[:, 0].copy_(seed)
        return powers
    powers = phase("seed_workspace", seed_workspace)

    def recurrence():
        torch.bmm(data, powers[:, 0], out=powers[:, 1])
        for index in range(2, groups):
            torch.baddbmm(
                powers[:, index - 2], data, powers[:, index - 1],
                beta=-1.0, alpha=2.0, out=powers[:, index],
            )
    phase("chebyshev_recurrence15", recurrence)

    spaces = phase(
        "coefficient_contract",
        lambda: torch.bmm(
            coefficients.mT.expand(batch, -1, -1),
            powers.view(batch, groups, n * seed_width),
        ).view(batch * groups, n, seed_width),
    )
    spaces = phase(
        "pivot40_rank32_whiten",
        lambda: sub._repeated_pivot40_rank32_whiten(spaces),
    )

    def assemble():
        return spaces.reshape(batch, groups, n, width).permute(
            0, 2, 1, 3
        ).reshape(batch, n, n)
    vectors = phase("assemble_groups", assemble)

    def pre_newton():
        gram = vectors.mT @ vectors
        return torch.baddbmm(
            vectors, vectors, gram, beta=1.5, alpha=-0.5
        )
    vectors = phase("pre_sylvester_newton", pre_newton)
    values = nodes.repeat_interleave(width).expand(batch, -1).contiguous()
    torch.set_float32_matmul_precision("high")

    def project():
        projected = vectors.mT @ (data @ vectors)
        return 0.5 * (projected + projected.mT)
    projected = phase("projected_full", project)
    rotation, repeated_risk = phase(
        "rotation_and_guard",
        lambda: sub._e908_repeated512_rotation_guard(projected, values),
    )
    vectors = phase(
        "apply_sylvester",
        lambda: vectors + vectors @ rotation,
    )

    def post_newton():
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return vectors @ gram
    vectors = phase("post_sylvester_newton", post_newton)
    torch.set_float32_matmul_precision(previous)
    risk_count = int(repeated_risk.sum().item())
    if risk_count:
        def repair():
            exact_values, exact_vectors = torch.linalg.eigh(
                data[repeated_risk].contiguous()
            )
            output_vectors = vectors.clone()
            output_values = values.clone()
            output_vectors[repeated_risk] = exact_vectors
            output_values[repeated_risk] = exact_values
            return output_vectors, output_values
        vectors, values = phase("risk_repair", repair)
    return (vectors, values), records, risk_count


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()} from {sub.__file__}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    repeated = data[sub.mixed_profile_masks(data)["repeated"]].contiguous()
    for _ in range(4):
        output = sub.mixed_repeated_krylov_eigh(repeated)
        del output
    phase_samples = {}
    total_samples = []
    checks = None
    risk_counts = []
    for _ in range(12):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output, records, risk_count = profiled(repeated)
        end.record()
        end.synchronize()
        total_samples.append(float(begin.elapsed_time(end)))
        risk_counts.append(risk_count)
        for label, start, stop in records:
            phase_samples.setdefault(label, []).append(
                float(start.elapsed_time(stop))
            )
        checks = list(check_implementation(repeated, output))
    medians = {
        name: statistics.median(values)
        for name, values in phase_samples.items()
    }
    result = {
        "experiment": "E1008b repeated43 exact DAG phase profile",
        "submission_sha256": EXPECTED,
        "submission_file": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "shape": list(repeated.shape),
        "checker": checks,
        "risk_counts": risk_counts,
        "total": {
            "median_ms": statistics.median(total_samples),
            "samples_ms": total_samples,
        },
        "phases": {
            name: {
                "median_ms": medians[name],
                "samples_ms": values,
            }
            for name, values in phase_samples.items()
        },
        "phase_sum_ms": sum(medians.values()),
        "mathematical_dag": [
            "Chebyshev powers T_0..T_15(A)W",
            "16 coefficient contractions form oversampled eigenspaces",
            "pivoted rank32 whitening is block-local, not globally orthogonal",
            "pre-Newton Q1=Q0(3I-Q0.TQ0)/2",
            "project H=Q1.T A Q1",
            "cross-group Sylvester K_ij=H_ij/(lambda_j-lambda_i)",
            "rotate Q2=Q1+Q1K",
            "post-Newton restores orthogonality after first-order rotation",
        ],
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "shape": result["shape"], "checker": checks,
        "total_median_ms": result["total"]["median_ms"],
        "phase_medians_ms": medians,
        "risk_counts": risk_counts,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
