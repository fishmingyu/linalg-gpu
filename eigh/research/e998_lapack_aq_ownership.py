"""E998: retain and transform LAPACK A@Q instead of recomputing it twice.

The fixed rank-96 RR already forms ``aq = A @ q`` for the whole batch.  The
outer top-16 repair currently discards that tensor, recomputes A@Q for the
selected rows, changes only 128 columns, and recomputes A@Q once again for its
certificate.  This prototype carries the original AQ plus the rank-96 local
rotation metadata across the function boundary.  For the selected rows it
applies both local rotations directly to AQ and evaluates the same residual
identity.  The experiment is research-only and never edits submission.py.
"""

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


EXPECTED_HASH = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e998_lapack_aq_ownership_e33fa851.json"
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_FAST = sub._lapack_even_fast_solver
ORIGINAL_GUARDED = sub._lapack_even_guarded_fast


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"E998 anchor changed: {label} count={source.count(old)}")
    return source.replace(old, new, 1)


def build_candidate():
    manual_source = inspect.getsource(ORIGINAL_MANUAL)
    manual_source = _replace_once(
        manual_source,
        "def lapack_even_manual(",
        "def e998_lapack_even_manual(",
        "manual name",
    )
    manual_source = _replace_once(
        manual_source,
        "    return_risk: bool = False,\n    child_low_precision_sign: bool = False,",
        "    return_risk: bool = False,\n"
        "    child_low_precision_sign: bool = False,\n"
        "    return_aq_metadata: bool = False,",
        "manual signature",
    )
    manual_source = _replace_once(
        manual_source,
        "    if fixed_rank96:\n        # The one-CTA fixed block directly merges repaired columns and emits",
        "    aq_metadata = None\n"
        "    if fixed_rank96:\n"
        "        # Retain only AQ and small RR metadata; clone the diagonal so\n"
        "        # this return value does not keep the full projected tensor alive.\n"
        "        if return_aq_metadata:\n"
        "            aq_metadata = (\n"
        "                aq, indices, rotation, local_values, values.clone()\n"
        "            )\n"
        "        # The one-CTA fixed block directly merges repaired columns and emits",
        "manual metadata",
    )
    manual_source = _replace_once(
        manual_source,
        "        return q, values, torch.stack((total, remaining), dim=1)\n    return q, values",
        "        risk_output = torch.stack((total, remaining), dim=1)\n"
        "        if return_aq_metadata:\n"
        "            return q, values, risk_output, aq_metadata\n"
        "        return q, values, risk_output\n"
        "    return q, values",
        "manual return",
    )
    namespace = dict(sub.__dict__)
    exec(compile(manual_source, "<e998_manual>", "exec"), namespace)
    candidate_manual = namespace["e998_lapack_even_manual"]

    fast_source = inspect.getsource(ORIGINAL_FAST)
    fast_source = _replace_once(
        fast_source,
        "def _lapack_even_fast_solver(",
        "def e998_lapack_even_fast_solver(",
        "fast name",
    )
    fast_source = _replace_once(
        fast_source,
        "        return_risk=return_risk,\n    )",
        "        return_risk=return_risk,\n"
        "        return_aq_metadata=True,\n"
        "    )",
        "fast metadata request",
    )
    namespace = dict(sub.__dict__)
    namespace["lapack_even_manual"] = candidate_manual
    exec(compile(fast_source, "<e998_fast>", "exec"), namespace)
    candidate_fast = namespace["e998_lapack_even_fast_solver"]

    guarded_source = inspect.getsource(ORIGINAL_GUARDED)
    guarded_source = _replace_once(
        guarded_source,
        "def _lapack_even_guarded_fast(",
        "def e998_lapack_even_guarded_fast(",
        "guarded name",
    )
    guarded_source = _replace_once(
        guarded_source,
        "    vectors, values, risk = _lapack_even_fast_solver(",
        "    vectors, values, risk, aq_metadata = _lapack_even_fast_solver(",
        "guarded metadata receive",
    )
    first_products = """    products = local_data @ local_vectors
    residual_energy = (
        products - local_vectors * local_values[:, None, :]
    ).square().sum(dim=1)"""
    retained_products = """    # Reconstruct A@Q after the rank-96 rotation and ordering from the
    # already-owned pre-RR product.  Only the selected top-16 rows move.
    base_aq, rr_indices, rr_rotation, rr_local_values, rr_base_values = (
        aq_metadata
    )
    products = base_aq[row_indices]
    local_rr_indices = rr_indices[row_indices]
    local_rr_rotation = rr_rotation[row_indices]
    rr_gather = local_rr_indices[:, None, :].expand(-1, n, -1)
    rr_selected_products = products.gather(2, rr_gather)
    rr_repaired_products = rr_selected_products @ local_rr_rotation
    products = products.clone()
    products.scatter_(2, rr_gather, rr_repaired_products)
    rr_values = rr_base_values[row_indices].clone()
    rr_values.scatter_(1, local_rr_indices, rr_local_values[row_indices])
    rr_values, rr_order = rr_values.sort(dim=1)
    products = products.gather(2, rr_order[:, None, :].expand(-1, n, -1))
    residual = products - local_vectors * local_values[:, None, :]
    residual_energy = residual.square().sum(dim=1)
    column_residual = residual.abs().sum(dim=1)"""
    guarded_source = _replace_once(
        guarded_source,
        first_products,
        retained_products,
        "first AQ",
    )
    repair_old = """    rotation, repaired_values = _e196_lapack_n128_leaf_eigh(projected)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, selected @ rotation)
    local_values = local_values.clone()"""
    repair_new = """    rotation, repaired_values = _e196_lapack_n128_leaf_eigh(projected)
    repaired = selected @ rotation
    repaired_products = selected_products @ rotation
    repaired_column_residual = (
        repaired_products - repaired * repaired_values[:, None, :]
    ).abs().sum(dim=1)
    column_residual.scatter_(1, column_indices, repaired_column_residual)
    repaired_residual = column_residual.amax(dim=1)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, repaired)
    local_values = local_values.clone()"""
    guarded_source = _replace_once(
        guarded_source,
        repair_old,
        repair_new,
        "second AQ",
    )
    certificate_old = """    repaired_products = local_data @ local_vectors
    repaired_residual = (
        repaired_products - local_vectors * local_values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-20)"""
    guarded_source = _replace_once(
        guarded_source,
        certificate_old,
        "    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-20)",
        "certificate AQ",
    )
    namespace = dict(sub.__dict__)
    namespace["_lapack_even_fast_solver"] = candidate_fast
    exec(compile(guarded_source, "<e998_guarded>", "exec"), namespace)
    return candidate_manual, candidate_fast, namespace["e998_lapack_even_guarded_fast"]


CANDIDATE_MANUAL, CANDIDATE_FAST, CANDIDATE_GUARDED = build_candidate()


@contextmanager
def patched(candidate: bool):
    sub._lapack_even_guarded_fast = CANDIDATE_GUARDED if candidate else ORIGINAL_GUARDED
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL_GUARDED


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    data = matrix()
    baseline = parent(data, False)
    candidate = parent(data, True)
    baseline_checker = check_implementation(data, baseline)
    candidate_checker = check_implementation(data, candidate)
    equivalence = {
        "q_max_abs": float((baseline[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((baseline[1] - candidate[1]).abs().amax()),
    }
    del baseline, candidate
    torch.cuda.synchronize()
    if not candidate_checker[0]:
        result = {
            "experiment": "E998 retained AQ ownership",
            "submission_sha256": digest,
            "baseline_checker": list(baseline_checker),
            "candidate_checker": list(candidate_checker),
            "equivalence": equivalence,
            "decision": "NO_GO_PUBLIC_CORRECTNESS",
        }
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return

    samples = {"production": [], "candidate": []}
    savings = []
    for repeat in range(24):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for use_candidate in order:
            label = "candidate" if use_candidate else "production"
            row[label] = elapsed(lambda c=use_candidate: parent(data, c))
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={repeat + 1:02d}/24 production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )

    audits = []
    for rotation_seed in (17, 5907, 99173, 20260703, 271828, 314159):
        value = matrix(rotation_seed)
        output = parent(value, True)
        checker = check_implementation(value, output)
        audits.append({"rotation": rotation_seed, "checker": list(checker)})
        print(f"rotation={rotation_seed} checker={checker}", flush=True)
        del value, output

    timing = {
        "pairs": 24,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    decision = (
        "CONTINUE"
        if timing["paired_saving_median_ms"] >= 0.30
        and all(row["checker"][0] for row in audits)
        else "NO_GO_PARENT_OR_ROTATION_GATE"
    )
    result = {
        "experiment": "E998 retained AQ ownership",
        "submission_sha256": digest,
        "baseline_checker": list(baseline_checker),
        "candidate_checker": list(candidate_checker),
        "equivalence": equivalence,
        "timing": timing,
        "audits": audits,
        "decision": decision,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"timing": timing, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
