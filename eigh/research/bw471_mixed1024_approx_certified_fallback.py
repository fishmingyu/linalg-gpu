"""Approximate-first dense solver with strict certified Xsyev fallback.

This research harness applies the current tensor-heavy n1024 dense specialist
to mixed1024's production exact35 subgroup.  It captures the output before the
specialist's internal certificate, computes checker-identical per-row eigen,
reconstruction, sorting, and orthogonality gates, and sends all risky rows to
one production BF16x9/ALG0 XsyevBatched fallback call.  The complete exact
branch timing includes pack, approximation, strict certificate, fallback,
transpose storage, and production origin scatter on the default CUDA queue.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import reference as ref
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw470_mixed1024_xsyev_padding import fill_padding
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_XSYEV = sub._xsyev_batched_inplace


@torch.no_grad()
def exact_group(data: torch.Tensor):
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    if route_flags != 16:
        raise RuntimeError(f"expected route 16, got {route_flags}")
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    group = torch.where(
        dense,
        torch.zeros_like(trace, dtype=torch.int64),
        torch.where(
            repeated,
            torch.ones_like(trace, dtype=torch.int64),
            torch.full_like(trace, 2, dtype=torch.int64),
        ),
    )
    counts = [
        int(value) for value in torch.bincount(group, minlength=3).cpu().tolist()
    ]
    permutation = torch.argsort(group, stable=True)
    packed = data[permutation]
    ordinary = counts[0] + counts[1]
    return (
        packed[ordinary:].contiguous(),
        permutation,
        ordinary,
        counts,
        stats,
    )


@contextmanager
def raw_certificate_passthrough():
    sub._certify_eigh_output = lambda data, vectors, values, *args, **kwargs: (
        vectors,
        values,
    )
    try:
        yield
    finally:
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE


@torch.no_grad()
def raw_dense(data: torch.Tensor, low_precision_sign: bool):
    with raw_certificate_passthrough():
        return sub._dense_1024_specialized(
            data, low_precision_sign=low_precision_sign
        )


@torch.no_grad()
def internal_certificate_scores(data, vectors, values):
    n = data.shape[-1]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        chunks = []
        for numerator, denominator, left, right in (
            (1, 4, -16, 17),
            (1, 2, -16, 17),
            (3, 4, -16, 17),
        ):
            center = numerator * n // denominator
            chunks.append(
                torch.arange(
                    max(0, center + left),
                    min(n, center + right),
                    device=data.device,
                )
            )
        indices = torch.cat(chunks)
        selected_vectors = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        residual = data @ selected_vectors - selected_vectors * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        eye = torch.eye(indices.numel(), device=data.device)
        orth_score = (
            selected_vectors.mT @ selected_vectors - eye
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1).clamp_min(1.0)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / value_scale
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= 0.975 * 200.0 * n * eps)
            & (orth_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * n * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orth_score)
            & torch.isfinite(ordering_score)
        )
        return {
            "eigen_score": eigen_score,
            "orthogonality_score": orth_score,
            "ordering_score": ordering_score,
            "safe": safe,
            "selected_columns": int(indices.numel()),
        }
    finally:
        torch.set_float32_matmul_precision(previous)


def matrix_l1(value: torch.Tensor):
    return torch.linalg.matrix_norm(value.double(), ord=1, dim=(-2, -1))


@torch.no_grad()
def strict_official_scores(data, vectors, values):
    """Return per-row versions of every official checker gate."""
    batch, n, _ = data.shape
    a = data.double()
    q = vectors.double()
    eigenvalues = values.double()
    aq = a @ q
    ql = q * eigenvalues[:, None, :]
    eigen_residual = matrix_l1(aq - ql)
    eigen_scale = matrix_l1(a)
    eps = torch.finfo(torch.float32).eps
    eigen_scaled = eigen_residual / (eps * n * eigen_scale.clamp_min(1.0e-30))
    del aq

    eye = torch.eye(n, device=data.device, dtype=torch.float64).expand(batch, -1, -1)
    orth_residual = matrix_l1(q.mT @ q - eye)
    orth_scaled = orth_residual / (eps * n)

    reconstruction_residual = matrix_l1(ql @ q.mT - a)
    reconstruction_scale = eigen_scale
    reconstruction_scaled = reconstruction_residual / (
        eps * n * reconstruction_scale.clamp_min(1.0e-30)
    )
    del a, q, ql, eye

    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    minimum_difference = (values[:, 1:] - values[:, :-1]).amin(dim=1)
    sort_allowed = 100.0 * n * eps * value_scale
    sorted_safe = minimum_difference >= -sort_allowed
    finite = torch.isfinite(vectors).flatten(1).all(dim=1) & torch.isfinite(values).all(dim=1)
    safe = (
        finite
        & sorted_safe
        & (eigen_scaled <= 200.0)
        & (reconstruction_scaled <= 400.0)
        & (orth_scaled <= 100.0)
    )
    return {
        "eigen_scaled": eigen_scaled,
        "reconstruction_scaled": reconstruction_scaled,
        "orthogonality_scaled": orth_scaled,
        "minimum_value_difference": minimum_difference,
        "sort_allowed": sort_allowed,
        "finite": finite,
        "safe": safe,
    }


def tensor_record(scores):
    result = {}
    for name, value in scores.items():
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu()
            result[name] = cpu.tolist()
            if cpu.dtype is not torch.bool:
                result[f"{name}_max"] = float(cpu.max())
                result[f"{name}_median"] = float(cpu.median())
        else:
            result[name] = value
    return result


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


@contextmanager
def traced_torch_eigh(trace):
    original = torch.linalg.eigh

    def wrapped(matrix, *args, **kwargs):
        row = {"shape": list(matrix.shape), "dtype": str(matrix.dtype)}
        try:
            output = original(matrix, *args, **kwargs)
            row["status"] = "ok"
            trace.append(row)
            return output
        except Exception as error:
            row["status"] = "exception"
            row["exception"] = repr(error)
            trace.append(row)
            raise

    torch.linalg.eigh = wrapped
    try:
        yield
    finally:
        torch.linalg.eigh = original


def timed_attempt(function):
    trace = []
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = None
    error = None
    try:
        with traced_torch_eigh(trace):
            output = function()
    except Exception as caught:
        error = repr(caught)
    end.record()
    end.synchronize()
    return {
        "elapsed_ms": begin.elapsed_time(end),
        "exception": error,
        "torch_eigh_trace": trace,
    }, output


@triton.jit
def _transpose_to_storage(
    vectors,
    storage,
    N: tl.constexpr,
    TILE: tl.constexpr,
):
    matrix = tl.program_id(0)
    row_tile = tl.program_id(1)
    column_tile = tl.program_id(2)
    row = row_tile * TILE + tl.arange(0, TILE)[:, None]
    column = column_tile * TILE + tl.arange(0, TILE)[None, :]
    values = tl.load(
        vectors + matrix * N * N + row * N + column
    )
    tl.store(
        storage + matrix * N * N + column * N + row,
        tl.trans(values),
    )


def transpose_to_storage(vectors, storage):
    _transpose_to_storage[(vectors.shape[0], 32, 32)](
        vectors,
        storage,
        N=1024,
        TILE=32,
        num_warps=8,
        num_stages=1,
    )


@torch.no_grad()
def strict_approx_with_fallback(data, low_precision_sign):
    vectors, values = raw_dense(data, low_precision_sign)
    scores = strict_official_scores(data, vectors, values)
    risk = ~scores["safe"]
    risk_indices = torch.nonzero(risk, as_tuple=False)[:, 0]
    if risk_indices.numel():
        fallback_input = data.index_select(0, risk_indices).contiguous()
        exact_vectors, exact_values = ORIGINAL_XSYEV(fallback_input)
        vectors.index_copy_(0, risk_indices, exact_vectors)
        values.index_copy_(0, risk_indices, exact_values)
    return vectors, values, scores, risk_indices


class ExactBranchRunner:
    def __init__(self, source, permutation, grouped_offset):
        self.source = source
        self.permutation = permutation
        self.grouped_offset = grouped_offset
        self.storage = torch.empty_like(source)
        self.output_q = torch.empty(
            (permutation.numel(), 1024, 1024), device=source.device
        )
        self.output_l = torch.empty(
            (permutation.numel(), 1024), device=source.device
        )

    def scatter(self, values):
        sub._bw431_scatter_exact_transpose[
            (self.source.shape[0], 32, 32)
        ](
            self.storage,
            values,
            self.permutation,
            self.output_q,
            self.output_l,
            grouped_offset=self.grouped_offset,
            N=1024,
            TILE=32,
            num_warps=8,
            num_stages=1,
        )

    @torch.no_grad()
    def production(self):
        clear_l2_cache()
        begin, packed, solved, scattered = [torch.cuda.Event(True) for _ in range(4)]
        begin.record()
        fill_padding(self.storage, self.source)
        packed.record()
        _, values = ORIGINAL_XSYEV(self.storage)
        solved.record()
        self.scatter(values)
        scattered.record()
        scattered.synchronize()
        return {
            "total_ms": begin.elapsed_time(scattered),
            "pack_ms": begin.elapsed_time(packed),
            "xsyev_ms": packed.elapsed_time(solved),
            "scatter_ms": solved.elapsed_time(scattered),
        }

    @torch.no_grad()
    def candidate(self, low_precision_sign):
        clear_l2_cache()
        events = [torch.cuda.Event(True) for _ in range(7)]
        begin, packed, approximated, certified, fallen_back, stored, scattered = events
        begin.record()
        fill_padding(self.storage, self.source)
        packed.record()
        approximation_exception = None
        try:
            vectors, values = raw_dense(self.storage, low_precision_sign)
        except Exception as error:
            approximation_exception = repr(error)
            vectors = None
            values = None
        approximated.record()
        if approximation_exception is None:
            scores = strict_official_scores(self.storage, vectors, values)
            risk_indices = torch.nonzero(~scores["safe"], as_tuple=False)[:, 0]
        else:
            # No pre-certificate output exists.  Treat every row as risky and
            # measure the only sound continuation: one full Xsyev fallback.
            risk_indices = torch.arange(
                self.storage.shape[0], device=self.storage.device
            )
        # Host-visible routing is part of the certificate control plane.
        risk_count = int(risk_indices.numel())
        certified.record()
        if risk_count:
            fallback_input = self.storage.index_select(0, risk_indices).contiguous()
            exact_vectors, exact_values = ORIGINAL_XSYEV(fallback_input)
            if vectors is None:
                vectors = exact_vectors
                values = exact_values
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


def paired_branch(runner, low_precision_sign, pairs):
    for candidate in (False, True, True, False):
        runner.candidate(low_precision_sign) if candidate else runner.production()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", False), ("candidate", True))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            record = (
                runner.candidate(low_precision_sign)
                if candidate else runner.production()
            )
            local[name] = record
            samples[name].append(record)
        deltas.append(
            local["candidate"]["total_ms"] - local["production"]["total_ms"]
        )
        print("branch", low_precision_sign, pair_index, local, flush=True)
    baseline = statistics.median(row["total_ms"] for row in samples["production"])
    candidate = statistics.median(row["total_ms"] for row in samples["candidate"])
    phase_names = [
        name for name, value in samples["candidate"][0].items()
        if isinstance(value, (int, float))
    ]
    return {
        "pairs": pairs,
        "low_precision_sign": low_precision_sign,
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "candidate_phase_medians": {
            name: statistics.median(row[name] for row in samples["candidate"])
            for name in phase_names
        },
        "production_phase_medians": {
            name: statistics.median(row[name] for row in samples["production"])
            for name in samples["production"][0].keys()
        },
        "samples": samples,
        "paired_deltas_ms": deltas,
    }


class ApproximateXsyev:
    def __init__(self, low_precision_sign):
        self.low_precision_sign = low_precision_sign

    def __call__(self, matrix):
        if matrix.shape[-1] != 1024:
            return ORIGINAL_XSYEV(matrix)
        vectors, values, _, _ = strict_approx_with_fallback(
            matrix, self.low_precision_sign
        )
        transpose_to_storage(vectors, matrix)
        return matrix.mT, values


@contextmanager
def approximate_patch(low_precision_sign):
    sub._xsyev_batched_inplace = ApproximateXsyev(low_precision_sign)
    try:
        yield
    finally:
        sub._xsyev_batched_inplace = ORIGINAL_XSYEV


@torch.no_grad()
def parent(data, low_precision_sign=None):
    if low_precision_sign is None:
        return sub.custom_kernel(data)
    with approximate_patch(low_precision_sign):
        return sub.custom_kernel(data)


def diagnostic_variant(source, exact_profiles, low_precision_sign):
    result = {"low_precision_sign": low_precision_sign}
    raw_attempt, raw = timed_attempt(
        lambda: raw_dense(source, low_precision_sign)
    )
    certified_attempt, certified = timed_attempt(
        lambda: sub._dense_1024_specialized(
            source, low_precision_sign=low_precision_sign
        )
    )
    result["raw_attempt"] = raw_attempt
    result["certified_attempt"] = certified_attempt
    if raw is None:
        result.update(
            {
                "raw_output_available": False,
                "strict_scores_available": False,
                "exception_fallback_count": int(source.shape[0]),
                "exception_fallback_shape": [int(source.shape[0]), 1024, 1024],
            }
        )
        if certified is not None:
            result["certified_checker"] = check_implementation(
                source, certified
            )
        return result
    try:
        internal = internal_certificate_scores(source, *raw)
        strict = strict_official_scores(source, *raw)
        changed = torch.zeros(
            (source.shape[0],), device=source.device, dtype=torch.bool
        )
        if certified is not None:
            changed = (
                (raw[0] - certified[0]).abs().flatten(1).amax(dim=1) > 0
            ) | ((raw[1] - certified[1]).abs().amax(dim=1) > 0)
        internal_risk = ~internal["safe"]
        strict_risk = ~strict["safe"]
        result.update(
            {
                "raw_output_available": True,
                "strict_scores_available": True,
                "raw_checker": check_implementation(source, raw),
                "certified_checker": (
                    check_implementation(source, certified)
                    if certified is not None else None
                ),
                "internal_certificate": tensor_record(internal),
                "internal_fallback_count": int(internal_risk.sum()),
                "internal_fallback_shape": [int(internal_risk.sum()), 1024, 1024],
                "internal_fallback_local_indices": torch.nonzero(
                    internal_risk, as_tuple=False
                )[:, 0].cpu().tolist(),
                "internal_fallback_profiles": [
                    exact_profiles[index]
                    for index in torch.nonzero(internal_risk, as_tuple=False)[:, 0].cpu().tolist()
                ],
                "certified_changed_local_indices": torch.nonzero(
                    changed, as_tuple=False
                )[:, 0].cpu().tolist(),
                "strict_official": tensor_record(strict),
                "strict_fallback_count": int(strict_risk.sum()),
                "strict_fallback_shape": [int(strict_risk.sum()), 1024, 1024],
                "strict_fallback_local_indices": torch.nonzero(
                    strict_risk, as_tuple=False
                )[:, 0].cpu().tolist(),
                "strict_fallback_profiles": [
                    exact_profiles[index]
                    for index in torch.nonzero(strict_risk, as_tuple=False)[:, 0].cpu().tolist()
                ],
            }
        )
        del raw, certified
    except Exception as error:
        result["score_exception"] = repr(error)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw471_mixed1024_approx_certified_fallback.json",
    )
    args = parser.parse_args()
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    source, permutation, grouped_offset, counts, _ = exact_group(data)
    if source.shape[0] != 35:
        raise RuntimeError(f"expected exact35, got {source.shape[0]}")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    exact_original_indices = permutation[grouped_offset:].cpu().tolist()
    exact_profiles = [ref._MIXED_PROFILES[int(labels[index])] for index in exact_original_indices]

    diagnostics = {
        str(low): diagnostic_variant(source, exact_profiles, low)
        for low in (True, False)
    }
    viable = [
        low for low in (True, False)
        if "exception" not in diagnostics[str(low)]
    ]
    branch_results = {}
    if viable:
        runner = ExactBranchRunner(source, permutation, grouped_offset)
        for low in viable:
            branch_results[str(low)] = paired_branch(runner, low, args.pairs)
    ranked = sorted(
        branch_results.items(), key=lambda item: item[1]["paired_delta_median_ms"]
    )
    best_key, best = ranked[0] if ranked else (None, None)
    exact_promotes = bool(
        best is not None
        and best["improvement_fraction"] >= 0.10
        and best["paired_delta_median_ms"] <= -0.10 * best["production_median_ms"]
        and best["candidate_faster_pairs"] >= 0.75 * args.pairs
    )
    result = {
        "submission_sha256": hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest(),
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "counts": {"dense": counts[0], "repeated": counts[1], "exact": counts[2]},
        "exact_original_indices": exact_original_indices,
        "exact_profiles": exact_profiles,
        "diagnostics": diagnostics,
        "exact_branch_ab": branch_results,
        "best": {"low_precision_sign": best_key, **best} if best else None,
        "exact_stage_promotes_ge_10pct": exact_promotes,
        "parent": None,
        "rotations": [],
        "submission_modified": False,
    }

    if exact_promotes:
        low = best_key == "True"
        parent_output = parent(data, low)
        result["parent"] = {
            "checker": check_implementation(data, parent_output)
        }
        if result["parent"]["checker"][0]:
            for global_seed in ROTATIONS:
                combined_seed = _combine(DECLARED_SEED, global_seed)
                local = generate_input(60, 1024, 2, combined_seed, "mixed")
                output = parent(local, low)
                result["rotations"].append(
                    {
                        "global_seed": global_seed,
                        "combined_seed": combined_seed,
                        "checker": check_implementation(local, output),
                    }
                )
                del local, output
        result["decision"] = (
            "promote for parent timing audit"
            if result["parent"]["checker"][0]
            and all(row["checker"][0] for row in result["rotations"])
            else "close: exact-stage winner failed complete parent"
        )
    else:
        result["decision"] = "close: approximate+strict fallback misses 10% exact-stage gate"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "diagnostics": result["diagnostics"],
        "best": result["best"],
        "parent": result["parent"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
