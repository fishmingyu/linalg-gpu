"""Audit route-local owned n96 solvers in mixed1024's exact35 branch.

The dense n1024 specialist reaches one batched ``torch.linalg.eigh`` on a
[70, 96, 96] boundary Rayleigh--Ritz problem.  This harness replaces only
that call with an owned n96 solver, preserving torch.linalg.eigh everywhere
else.  It records the matrix semantics and numerical health before treating
the resulting full n1024 output with checker-identical, per-row gates.  Risk
rows are sent to one production Xsyev call for an end-to-end timing audit.

This is deliberately a research-only harness.  In particular, an all-row
fallback is reported as a failed approximate route rather than evidence of a
correct approximate solver.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import traceback

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw471_mixed1024_approx_certified_fallback import (
    ExactBranchRunner,
    exact_group,
    raw_certificate_passthrough,
    strict_official_scores,
    tensor_record,
    transpose_to_storage,
)
from research.bw470_mixed1024_xsyev_padding import fill_padding
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_XSYEV = sub._xsyev_batched_inplace
SOLVERS = {
    "e204_rankdef": sub._e204_rankdef_n96_eigh,
    "small_n96": sub._small_n96_eigh,
}


def matrix_l1(value: torch.Tensor) -> torch.Tensor:
    return torch.linalg.matrix_norm(value.double(), ord=1, dim=(-2, -1))


@contextmanager
def route_local_n96(solver_name: str, capture: dict | None = None):
    """Replace only the known dense1024 boundary RR eigensolve.

    Both owned assets return (vectors, values), whereas torch.linalg.eigh and
    dense512_manual_eigh's call site expect (values, vectors).
    """
    solver = SOLVERS[solver_name]

    def wrapped(matrix, *args, **kwargs):
        if tuple(matrix.shape) == (70, 96, 96):
            vectors, values = solver(matrix)
            if capture is not None and "matrix" not in capture:
                capture["matrix"] = matrix.detach().clone()
                capture["vectors"] = vectors.detach().clone()
                capture["values"] = values.detach().clone()
                frames = traceback.extract_stack(limit=8)
                capture["stack"] = [
                    {
                        "file": Path(frame.filename).name,
                        "line": frame.lineno,
                        "function": frame.name,
                    }
                    for frame in frames[:-1]
                ]
            return values, vectors
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapped
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def raw_route(data: torch.Tensor, solver_name: str):
    capture = {}
    with raw_certificate_passthrough(), route_local_n96(solver_name, capture):
        output = sub._dense_1024_specialized(
            data, low_precision_sign=True
        )
    return output, capture


@torch.no_grad()
def local_solver_audit(capture: dict, exact_profiles: list[str]):
    matrix = capture["matrix"]
    vectors = capture["vectors"]
    values = capture["values"]
    finite_input = torch.isfinite(matrix).flatten(1).all(dim=1)
    nan_count = torch.isnan(matrix).flatten(1).sum(dim=1)
    inf_count = torch.isinf(matrix).flatten(1).sum(dim=1)
    finite_indices = torch.nonzero(finite_input, as_tuple=False)[:, 0]
    parent_rows = finite_indices.remainder(35)

    # torch.linalg.eigh defaults to UPLO='L'.  Reconstruct exactly the
    # symmetric matrix represented by the lower triangle for local scores.
    local = matrix.index_select(0, finite_indices).contiguous()
    symmetric = torch.tril(local) + torch.tril(local, diagonal=-1).mT
    exact_values, _ = ORIGINAL_EIGH(symmetric)
    local_vectors = vectors.index_select(0, finite_indices)
    local_values = values.index_select(0, finite_indices)
    batch, n, _ = symmetric.shape
    eps = torch.finfo(torch.float32).eps
    a = symmetric.double()
    q = local_vectors.double()
    l = local_values.double()
    scale = matrix_l1(a).clamp_min(1.0e-30)
    eigen_scaled = matrix_l1(a @ q - q * l[:, None, :]) / (
        eps * n * scale
    )
    eye = torch.eye(n, device=a.device, dtype=torch.float64).expand(
        batch, -1, -1
    )
    orthogonality_scaled = matrix_l1(q.mT @ q - eye) / (eps * n)
    reconstruction_scaled = matrix_l1((q * l[:, None, :]) @ q.mT - a) / (
        eps * n * scale
    )
    value_relative_max = (
        (local_values - exact_values).abs().amax(dim=1)
        / exact_values.abs().amax(dim=1).clamp_min(1.0e-30)
    )
    value_scale = local_values.abs().amax(dim=1).clamp_min(1.0)
    minimum_difference = (
        local_values[:, 1:] - local_values[:, :-1]
    ).amin(dim=1)
    finite_output = (
        torch.isfinite(local_vectors).flatten(1).all(dim=1)
        & torch.isfinite(local_values).all(dim=1)
    )
    local_safe = (
        finite_output
        & (eigen_scaled <= 200.0)
        & (orthogonality_scaled <= 100.0)
        & (reconstruction_scaled <= 400.0)
        & (minimum_difference >= -100.0 * n * eps * value_scale)
    )
    both_children_finite = finite_input[:35] & finite_input[35:]
    finite_profile_counts = {}
    for index in torch.nonzero(both_children_finite, as_tuple=False)[:, 0].cpu().tolist():
        profile = exact_profiles[index]
        finite_profile_counts[profile] = finite_profile_counts.get(profile, 0) + 1

    def vector(value):
        return value.detach().cpu().tolist()

    return {
        "semantics": {
            "source": "dense512_manual_eigh child boundary Rayleigh-Ritz",
            "input_batch": 35,
            "root_child_batch": 70,
            "child_dimension": 512,
            "boundary_width_each_side": 48,
            "projected_shape": [70, 96, 96],
            "call_stack": capture["stack"],
            "owned_output_order": ["vectors", "values"],
            "callsite_output_order": ["values", "vectors"],
        },
        "input": {
            "finite_count": int(finite_input.sum()),
            "nonfinite_count": int((~finite_input).sum()),
            "finite_local_indices": vector(finite_indices),
            "nan_count_per_local_row": vector(nan_count),
            "inf_count_per_local_row": vector(inf_count),
            "all_nan_local_count": int((nan_count == 96 * 96).sum()),
            "both_children_finite_parent_count": int(both_children_finite.sum()),
            "both_children_finite_parent_indices": vector(
                torch.nonzero(both_children_finite, as_tuple=False)[:, 0]
            ),
            "both_children_finite_profiles": finite_profile_counts,
            "finite_local_parent_rows": vector(parent_rows),
        },
        "finite_subset_reference": {
            "negative_eigenvalue_count_per_row": vector(
                (exact_values < 0).sum(dim=1)
            ),
            "minimum_eigenvalue_per_row": vector(exact_values.amin(dim=1)),
            "maximum_eigenvalue_per_row": vector(exact_values.amax(dim=1)),
            "not_rankdef_positive": bool((exact_values < 0).any()),
        },
        "finite_subset_solver_scores": {
            "finite_output_count": int(finite_output.sum()),
            "strict_safe_count": int(local_safe.sum()),
            "strict_safe_local_indices_within_finite_subset": vector(
                torch.nonzero(local_safe, as_tuple=False)[:, 0]
            ),
            "eigen_scaled": vector(eigen_scaled),
            "eigen_scaled_max": float(eigen_scaled.max()),
            "orthogonality_scaled": vector(orthogonality_scaled),
            "orthogonality_scaled_max": float(orthogonality_scaled.max()),
            "reconstruction_scaled": vector(reconstruction_scaled),
            "reconstruction_scaled_max": float(reconstruction_scaled.max()),
            "value_relative_max": vector(value_relative_max),
            "value_relative_max_max": float(value_relative_max.max()),
            "minimum_value_difference": vector(minimum_difference),
        },
    }


@torch.no_grad()
def diagnostic(source, exact_profiles, solver_name):
    result = {"solver": solver_name, "low_precision_sign": True}
    try:
        (vectors, values), capture = raw_route(source, solver_name)
        result["exception"] = None
        result["local_audit"] = local_solver_audit(capture, exact_profiles)
        strict = strict_official_scores(source, vectors, values)
        result["raw_output"] = {
            "finite_parent_count": int(
                (
                    torch.isfinite(vectors).flatten(1).all(dim=1)
                    & torch.isfinite(values).all(dim=1)
                ).sum()
            ),
            "strict_official": tensor_record(strict),
            "strict_safe_count": int(strict["safe"].sum()),
            "strict_risk_count": int((~strict["safe"]).sum()),
            "strict_risk_shape": [int((~strict["safe"]).sum()), 1024, 1024],
            "strict_risk_indices": torch.nonzero(
                ~strict["safe"], as_tuple=False
            )[:, 0].cpu().tolist(),
        }
    except Exception as error:
        result["exception"] = repr(error)
    return result


class RouteLocalRunner(ExactBranchRunner):
    @torch.no_grad()
    def candidate(self, solver_name):
        clear_l2_cache()
        events = [torch.cuda.Event(True) for _ in range(7)]
        begin, packed, approximated, certified, fallen_back, stored, scattered = events
        begin.record()
        fill_padding(self.storage, self.source)
        packed.record()
        approximation_exception = None
        try:
            (vectors, values), _ = raw_route(self.storage, solver_name)
        except Exception as error:
            approximation_exception = repr(error)
            vectors = None
            values = None
        approximated.record()
        if approximation_exception is None:
            scores = strict_official_scores(self.storage, vectors, values)
            risk_indices = torch.nonzero(
                ~scores["safe"], as_tuple=False
            )[:, 0]
            del scores
        else:
            risk_indices = torch.arange(
                self.storage.shape[0], device=self.storage.device
            )
        risk_count = int(risk_indices.numel())
        certified.record()
        if risk_count:
            fallback_input = self.storage.index_select(
                0, risk_indices
            ).contiguous()
            exact_vectors, exact_values = ORIGINAL_XSYEV(fallback_input)
            if vectors is None:
                vectors, values = exact_vectors, exact_values
            else:
                vectors.index_copy_(0, risk_indices, exact_vectors)
                values.index_copy_(0, risk_indices, exact_values)
        fallen_back.record()
        transpose_to_storage(vectors, self.storage)
        stored.record()
        self.scatter(values)
        scattered.record()
        scattered.synchronize()
        return {
            "total_ms": begin.elapsed_time(scattered),
            "pack_ms": begin.elapsed_time(packed),
            "approximate_ms": packed.elapsed_time(approximated),
            "strict_certificate_ms": approximated.elapsed_time(certified),
            "fallback_ms": certified.elapsed_time(fallen_back),
            "store_transpose_ms": fallen_back.elapsed_time(stored),
            "scatter_ms": stored.elapsed_time(scattered),
            "risk_count": risk_count,
            "approximation_exception": approximation_exception,
        }


def paired_branch(runner, solver_name, pairs):
    for candidate in (False, True, True, False):
        runner.candidate(solver_name) if candidate else runner.production()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", False), ("candidate", True))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            record = (
                runner.candidate(solver_name)
                if candidate
                else runner.production()
            )
            local[name] = record
            samples[name].append(record)
        delta = local["candidate"]["total_ms"] - local["production"]["total_ms"]
        deltas.append(delta)
        print(solver_name, pair_index, local, flush=True)
    baseline = statistics.median(
        row["total_ms"] for row in samples["production"]
    )
    candidate = statistics.median(
        row["total_ms"] for row in samples["candidate"]
    )
    numeric_names = [
        name for name, value in samples["candidate"][0].items()
        if isinstance(value, (int, float))
    ]
    return {
        "pairs": pairs,
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "candidate_phase_medians": {
            name: statistics.median(row[name] for row in samples["candidate"])
            for name in numeric_names
        },
        "production_phase_medians": {
            name: statistics.median(row[name] for row in samples["production"])
            for name in samples["production"][0]
        },
        "paired_deltas_ms": deltas,
        "samples": samples,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw472_mixed1024_n96_route_local_audit.json",
    )
    args = parser.parse_args()
    submission_sha256 = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if submission_sha256 != EXPECTED_SHA256:
        raise RuntimeError(
            f"frozen submission changed: {submission_sha256} != {EXPECTED_SHA256}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    source, permutation, grouped_offset, counts, _ = exact_group(data)
    if source.shape != (35, 1024, 1024):
        raise RuntimeError(f"expected exact35, got {source.shape}")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    exact_original_indices = permutation[grouped_offset:].cpu().tolist()
    exact_profiles = [
        ref._MIXED_PROFILES[int(labels[index])]
        for index in exact_original_indices
    ]

    diagnostics = {
        solver: diagnostic(source, exact_profiles, solver)
        for solver in SOLVERS
    }
    runner = RouteLocalRunner(source, permutation, grouped_offset)
    branch = {
        solver: paired_branch(runner, solver, args.pairs)
        for solver in SOLVERS
    }
    ranked = sorted(
        branch.items(), key=lambda item: item[1]["paired_delta_median_ms"]
    )
    best_solver, best = ranked[0]
    numerical_applicable = bool(
        diagnostics[best_solver]["exception"] is None
        and diagnostics[best_solver]["local_audit"]["input"]["nonfinite_count"] == 0
        and diagnostics[best_solver]["raw_output"]["strict_risk_count"] < 35
    )
    exact_gate = bool(
        numerical_applicable
        and best["improvement_fraction"] >= 0.10
        and best["paired_delta_median_ms"] <= -0.10 * best["production_median_ms"]
        and best["candidate_faster_pairs"] >= 0.75 * args.pairs
    )
    final_sha256 = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    result = {
        "submission_sha256": submission_sha256,
        "submission_sha256_after": final_sha256,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": DECLARED_SEED, "actual": ACTUAL_SEED},
        "counts": {"dense": counts[0], "repeated": counts[1], "exact": counts[2]},
        "exact_original_indices": exact_original_indices,
        "exact_profiles": exact_profiles,
        "diagnostics": diagnostics,
        "exact_branch_ab": branch,
        "best": {"solver": best_solver, **best},
        "numerical_applicable": numerical_applicable,
        "exact_stage_promotes_ge_10pct": exact_gate,
        "complete_mixed_parent": None,
        "rotations": [],
        "submission_modified": False,
        "decision": (
            "promote to complete mixed parent"
            if exact_gate
            else "close: n96 input is already nonfinite upstream; all-row fallback is not an approximate solution"
        ),
    }
    if final_sha256 != submission_sha256:
        raise RuntimeError(
            f"submission changed during audit: {submission_sha256} -> {final_sha256}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "diagnostic_summary": {
            solver: {
                "exception": row["exception"],
                "finite_n96": row.get("local_audit", {}).get("input", {}).get("finite_count"),
                "nonfinite_n96": row.get("local_audit", {}).get("input", {}).get("nonfinite_count"),
                "local_safe": row.get("local_audit", {}).get("finite_subset_solver_scores", {}).get("strict_safe_count"),
                "raw_parent_finite": row.get("raw_output", {}).get("finite_parent_count"),
                "raw_parent_safe": row.get("raw_output", {}).get("strict_safe_count"),
            }
            for solver, row in diagnostics.items()
        },
        "best": result["best"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
