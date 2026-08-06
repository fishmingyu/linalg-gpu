"""Locate the first non-finite stage in mixed1024 exact35 approximation.

This is a research-only trace of the current dense n1024 specialist.  It
monkey-patches only instrumentation wrappers around the production functions;
``submission.py`` is never modified.  Every wrapper records per-batch-row
finite/NaN/Inf health, which lets the report assign each failed original
parent to its first bad root or child stage instead of blaming the terminal
n96 Rayleigh--Ritz eigensolve.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path

import torch

import reference as ref
import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw471_mixed1024_approx_certified_fallback import (
    exact_group,
    raw_certificate_passthrough,
)
from research.tmp_mixed1024_owned import mixed_labels


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "55c90e01631c9d5ddc9fc08efe2d3986c323768b36d1131fd12e9d5207c58c1d"
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def row_health(value: torch.Tensor) -> dict:
    flat = value.detach().reshape(value.shape[0], -1)
    finite = torch.isfinite(flat)
    nan_count = torch.isnan(flat).sum(dim=1)
    inf_count = torch.isinf(flat).sum(dim=1)
    finite_abs_max = torch.where(
        finite, flat.abs(), torch.zeros((), device=flat.device, dtype=flat.dtype)
    ).amax(dim=1)
    # Reduction results are copied immediately: several production routines
    # update their input in place after a wrapper returns.
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": finite.all(dim=1).cpu().tolist(),
        "nan_count": nan_count.cpu().tolist(),
        "inf_count": inf_count.cpu().tolist(),
        "finite_abs_max": finite_abs_max.float().cpu().tolist(),
    }


class Trace:
    def __init__(self):
        self.events: list[dict] = []
        self.counts: dict[str, int] = {}

    def add(self, name: str, phase: str, value):
        if not isinstance(value, torch.Tensor) or value.ndim == 0:
            return
        key = f"{name}:{phase}"
        invocation = self.counts.get(key, 0)
        self.counts[key] = invocation + 1
        self.events.append(
            {
                "order": len(self.events),
                "name": name,
                "phase": phase,
                "invocation": invocation,
                **row_health(value),
            }
        )

    def add_output(self, name: str, output):
        if isinstance(output, torch.Tensor):
            self.add(name, "output", output)
        elif isinstance(output, (tuple, list)):
            for index, value in enumerate(output):
                self.add(name, f"output{index}", value)


@contextmanager
def patch_function(owner, name: str, replacement):
    original = getattr(owner, name)
    setattr(owner, name, replacement(original))
    try:
        yield original
    finally:
        setattr(owner, name, original)


def traced_wrapper(trace: Trace, label: str):
    def decorate(original):
        def wrapped(*args, **kwargs):
            for index, value in enumerate(args):
                if isinstance(value, torch.Tensor):
                    trace.add(label, f"input{index}", value)
            output = original(*args, **kwargs)
            trace.add_output(label, output)
            return output

        return wrapped

    return decorate


def traced_boundary_eigh(trace: Trace):
    def decorate(original):
        def wrapped(matrix, *args, **kwargs):
            if tuple(matrix.shape) == (70, 96, 96):
                trace.add("boundary_eigh", "input0", matrix)
                # Continue through a non-finite batch so later stages can be
                # classified too.  The output is not credited as correctness.
                vectors, values = sub._small_n96_eigh(matrix)
                trace.add("boundary_eigh", "output_values", values)
                trace.add("boundary_eigh", "output_vectors", vectors)
                return values, vectors
            output = original(matrix, *args, **kwargs)
            return output

        return wrapped

    return decorate


@torch.no_grad()
def run_trace(source: torch.Tensor, low_precision_sign: bool) -> dict:
    trace = Trace()
    names = (
        "_e189_fused_n1024_lanczos3",
        "_e192_fused_n512_lanczos5",
        "_e485_float_sign_projector",
        "normalize_columns_",
        "_e084_cholesky_orthonormalize512",
        "_e084_cholesky_orthonormalize256",
        "_e084_factor512",
        "_e084_solve512",
        "_e084_potrf256_strided",
        "_e084_trsm256_simt_strided",
        "_e084_trsm256_tensor_strided",
        "_e208_dense1024_leaf_eigh",
        "spectral_split_fast_cholesky",
    )
    error = None
    output = None
    with ExitStack() as stack:
        for name in names:
            stack.enter_context(
                patch_function(sub, name, traced_wrapper(trace, name))
            )
        stack.enter_context(
            patch_function(torch.linalg, "eigh", traced_boundary_eigh(trace))
        )
        stack.enter_context(raw_certificate_passthrough())
        try:
            output = sub._dense_1024_specialized(
                source, low_precision_sign=low_precision_sign
            )
        except Exception as caught:
            error = repr(caught)
    output_health = None
    if output is not None:
        output_health = {
            "vectors": row_health(output[0]),
            "values": row_health(output[1]),
        }
    return {
        "low_precision_sign": low_precision_sign,
        "exception": error,
        "events": trace.events,
        "output": output_health,
    }


def event_parent_state(event: dict, parent_count: int = 35):
    rows = len(event["finite"])
    if rows not in (parent_count, 2 * parent_count, 4 * parent_count):
        return None
    state = [True] * parent_count
    bad_local = []
    for index, finite in enumerate(event["finite"]):
        if not finite:
            state[index % parent_count] = False
            bad_local.append(index)
    return state, bad_local


def classify_first(trace_result: dict, profiles: list[str]) -> dict:
    first: list[dict | None] = [None] * 35
    relevant_events = []
    for event in trace_result["events"]:
        state = event_parent_state(event)
        if state is None:
            continue
        parent_state, bad_local = state
        bad_parents = [index for index, finite in enumerate(parent_state) if not finite]
        if bad_parents:
            relevant_events.append(
                {
                    "order": event["order"],
                    "name": event["name"],
                    "phase": event["phase"],
                    "invocation": event["invocation"],
                    "shape": event["shape"],
                    "bad_local_rows": bad_local,
                    "bad_parent_rows": bad_parents,
                }
            )
        for parent in bad_parents:
            if first[parent] is None:
                first[parent] = {
                    "order": event["order"],
                    "name": event["name"],
                    "phase": event["phase"],
                    "invocation": event["invocation"],
                    "shape": event["shape"],
                }
    rows = []
    frequency: dict[str, int] = {}
    profile_frequency: dict[str, dict[str, int]] = {}
    for parent, profile in enumerate(profiles):
        stage = first[parent]
        key = "finite" if stage is None else (
            f"{stage['name']}:{stage['phase']}:{stage['invocation']}:{stage['shape']}"
        )
        frequency[key] = frequency.get(key, 0) + 1
        local = profile_frequency.setdefault(profile, {})
        local[key] = local.get(key, 0) + 1
        rows.append({"parent": parent, "profile": profile, "first": stage})
    return {
        "per_parent": rows,
        "frequency": frequency,
        "profile_frequency": profile_frequency,
        "relevant_events": relevant_events,
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw473_mixed1024_first_nonfinite.json",
    )
    args = parser.parse_args()
    sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"submission changed: {sha}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    source, permutation, grouped_offset, counts, _ = exact_group(data)
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    original_indices = permutation[grouped_offset:].cpu().tolist()
    profiles = [
        ref._MIXED_PROFILES[int(labels[index])] for index in original_indices
    ]
    traces = {
        str(low): run_trace(source, low) for low in (True, False)
    }
    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": DECLARED_SEED, "actual": ACTUAL_SEED},
        "counts": {"dense": counts[0], "repeated": counts[1], "exact": counts[2]},
        "exact_original_indices": original_indices,
        "exact_profiles": profiles,
        "traces": traces,
        "classification": {
            key: classify_first(value, profiles) for key, value in traces.items()
        },
        "submission_modified": False,
    }
    final_sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during trace: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        key: {
            "exception": traces[key]["exception"],
            "frequency": result["classification"][key]["frequency"],
            "profile_frequency": result["classification"][key]["profile_frequency"],
        }
        for key in traces
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
