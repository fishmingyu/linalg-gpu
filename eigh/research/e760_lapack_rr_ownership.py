"""E760: ownership ablations for LAPACK-even512's repeated local RR."""

from __future__ import annotations

import contextlib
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


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
EXPECTED_GPU_UUID = "1a3926c2-7fb0-74c6-559b-f515e8514813"
OUTPUT = ROOT / "results/e760_lapack_rr_ownership.json"
DECLARED_SEED = 780001
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
BROAD_ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 31,
    41, 42, 97, 127, 257, 313, 509, 1021,
)
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_FAST = sub._lapack_even_fast_solver
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment() -> dict:
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    if current != default:
        raise RuntimeError("default stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def build_rank64_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e760_rank64_manual(", 1
    )
    risk_anchor = '''    if return_risk:
        scale = values.abs().amax(dim=1).clamp_min(1e-20).square()
        total = row_energy.sum(dim=-1) / scale
        remaining = (row_energy.sum(dim=-1) - top.values.sum(dim=-1)) / scale
        return q, values, torch.stack((total, remaining), dim=1)
'''
    risk_replacement = '''    if return_risk:
        scale = values.abs().amax(dim=1).clamp_min(1e-20).square()
        total = row_energy.sum(dim=-1) / scale
        # Keep the outer top16 ownership mask bitwise tied to production's
        # rank96 tail energy while independently reducing only the base RR.
        risk_top = row_energy.topk(96, dim=-1)
        remaining = (
            row_energy.sum(dim=-1) - risk_top.values.sum(dim=-1)
        ) / scale
        return q, values, torch.stack((total, remaining), dim=1)
'''
    if source.count(risk_anchor) != 1:
        raise RuntimeError("rank64 risk anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(risk_anchor, risk_replacement, 1), namespace)
    return namespace["e760_rank64_manual"]


def build_skip_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e760_skip_base_manual(", 1
    )
    repair_anchor = '''    top = row_energy.topk(repair_rank, dim=-1)
    indices = top.indices
    gather = indices[:, None, :].expand(-1, n, -1)
    selected = q.gather(2, gather)
    rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
    local = rows.gather(
        2, indices[:, None, :].expand(-1, repair_rank, -1)
    )
    if repair_rank == 96:
        rotation, local_values = _small_n96_eigh(local)
    else:
        local_values, rotation = torch.linalg.eigh(local)
    repaired = selected @ rotation
    # The guarded caller applies the authoritative full-n512 Newton step
    # after its local repair and fallback decisions.  Avoid a nested rank-96
    # polar correction here; the global correction contracts the same error.
    base_q = q
    q = q.clone()
    q.scatter_(2, gather, repaired)
    values = values.clone()
    values.scatter_(1, indices, local_values)
'''
    skip_replacement = '''    # Preserve all row-energy/risk ownership, but
    # deliberately leave the base eigensystem unrotated for ablation B.
    top = row_energy.topk(repair_rank, dim=-1)
    base_q = q
'''
    if source.count(repair_anchor) != 1:
        raise RuntimeError("skip-base repair anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(repair_anchor, skip_replacement, 1), namespace)
    return namespace["e760_skip_base_manual"]


def build_selective_manual():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e760_selective_manual(", 1
    )
    insert_anchor = '''    values = values.clone()
    values.scatter_(1, indices, local_values)

    if guard_rank > repair_rank and guard_fraction > 0:
'''
    selective = '''    values = values.clone()
    values.scatter_(1, indices, local_values)

    # Candidate C: rank64 remains the all-row base owner, but the thirty-two
    # production-risk rows retain the exact rank96 base rotation before the
    # outer rank128 repair.  This is the minimum hybrid implied by A's sole
    # new hard-fallback row, and avoids expanding any repair mask.
    risk_top = row_energy.topk(96, dim=-1)
    risk_scale = values.abs().amax(dim=1).clamp_min(1e-20).square()
    risk_remaining = (
        row_energy.sum(dim=-1) - risk_top.values.sum(dim=-1)
    ) / risk_scale
    selective_rows = risk_remaining.topk(min(batch, 32)).indices
    selective_q = base_q[selective_rows]
    selective_projected = projected[selective_rows]
    selective_values = selective_projected.diagonal(dim1=-2, dim2=-1)
    selective_indices = risk_top.indices[selective_rows]
    selective_gather = selective_indices[:, None, :].expand(-1, n, -1)
    selected = selective_q.gather(2, selective_gather)
    rows = selective_projected.gather(
        1, selective_indices[:, :, None].expand(-1, -1, n)
    )
    local = rows.gather(
        2, selective_indices[:, None, :].expand(-1, 96, -1)
    )
    rotation, local_values = _small_n96_eigh(local)
    local_q = selective_q.clone()
    local_q.scatter_(2, selective_gather, selected @ rotation)
    local_value_rows = selective_values.clone()
    local_value_rows.scatter_(1, selective_indices, local_values)
    q[selective_rows] = local_q
    values[selective_rows] = local_value_rows
    # The public risk contract remains the production top96 tail.
    top = risk_top

    if guard_rank > repair_rank and guard_fraction > 0:
'''
    if source.count(insert_anchor) != 1:
        raise RuntimeError("selective repair insertion anchor changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(insert_anchor, selective, 1), namespace)
    return namespace["e760_selective_manual"]


def build_fast(name: str, manual, repair_rank: int):
    source = inspect.getsource(ORIGINAL_FAST).replace(
        "def _lapack_even_fast_solver(", f"def e760_fast_{name}(", 1
    )
    if repair_rank != 96:
        anchor = "        repair_rank=96,"
        replacement = f"        repair_rank={repair_rank},"
        if source.count(anchor) != 1:
            raise RuntimeError("fast repair-rank anchor changed")
        source = source.replace(anchor, replacement, 1)
    namespace = dict(sub.__dict__)
    namespace["lapack_even_manual"] = manual
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[f"e760_fast_{name}"]


RANK64_MANUAL = build_rank64_manual()
SKIP_MANUAL = build_skip_manual()
SELECTIVE_MANUAL = build_selective_manual()
FAST_VARIANTS = {
    "production": ORIGINAL_FAST,
    "A_rank64": build_fast("rank64", RANK64_MANUAL, 64),
    "B_skip_base_rr": build_fast("skip_base_rr", SKIP_MANUAL, 96),
    "C_rank64_plus_risk32_rank96": build_fast(
        "selective", SELECTIVE_MANUAL, 64
    ),
}


def matrix_for(rotation=None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_even_spectrum",
        ),
        declared,
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def checked(data: torch.Tensor, output) -> dict:
    checker = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": list(checker),
        "finite": finite,
        "passed": bool(checker[0] and finite),
    }


@torch.no_grad()
def failure_distribution(data: torch.Tensor, output) -> dict:
    q, values = output
    eps_n = torch.finfo(torch.float32).eps * data.shape[-1]
    aq = data @ q
    eigen_residual = (aq - q * values[:, None, :]).abs().sum(dim=1).amax(dim=1)
    matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen_scaled = eigen_residual / (eps_n * matrix_scale)
    gram = q.mT @ q
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    orth_scaled = gram.abs().sum(dim=1).amax(dim=1) / eps_n
    eigen_failed = eigen_scaled > 200.0
    orth_failed = orth_scaled > 100.0
    eigen_indices = [
        int(value) for value in torch.nonzero(eigen_failed)[:, 0].cpu().tolist()
    ]
    orth_indices = [
        int(value) for value in torch.nonzero(orth_failed)[:, 0].cpu().tolist()
    ]
    return {
        "classification": (
            "eigen_and_orth"
            if eigen_indices and orth_indices
            else "eigen"
            if eigen_indices
            else "orth"
            if orth_indices
            else "other_checker_gate"
        ),
        "eigen_failed_count": len(eigen_indices),
        "orth_failed_count": len(orth_indices),
        "eigen_failed_indices": eigen_indices,
        "orth_failed_indices": orth_indices,
        "eigen_scaled_max": float(eigen_scaled.amax().item()),
        "orth_scaled_max": float(orth_scaled.amax().item()),
    }


@contextlib.contextmanager
def patched_fast(fast):
    sub._lapack_even_fast_solver = fast
    try:
        yield
    finally:
        sub._lapack_even_fast_solver = ORIGINAL_FAST


@torch.no_grad()
def parent(data: torch.Tensor, fast):
    with patched_fast(fast):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit(data: torch.Tensor, fast) -> dict:
    keys = row_keys(data)
    if len(set(keys)) != len(keys):
        raise RuntimeError("row fingerprint collision")
    index_by_key = {key: index for index, key in enumerate(keys)}

    raw_vectors, raw_values, risk = fast(data, return_risk=True)
    risk_order = risk[:, 1].argsort(descending=True)
    risk_rank = torch.empty_like(risk_order)
    risk_rank.scatter_(
        0,
        risk_order,
        torch.arange(data.shape[0], device=data.device, dtype=torch.int64),
    )
    raw_record = {
        "finite": bool(
            torch.isfinite(raw_vectors).all().item()
            and torch.isfinite(raw_values).all().item()
            and torch.isfinite(risk).all().item()
        ),
        "risk_top16_indices": sorted(
            int(value) for value in risk[:, 1].topk(16).indices.cpu().tolist()
        ),
        "risk_total_min_max": [
            float(risk[:, 0].amin().item()),
            float(risk[:, 0].amax().item()),
        ],
        "risk_remaining_min_max": [
            float(risk[:, 1].amin().item()),
            float(risk[:, 1].amax().item()),
        ],
    }
    del raw_vectors, raw_values, risk, risk_order

    hard_keys = []
    certificate_keys = []

    def safe_wrapper(local: torch.Tensor):
        hard_keys.extend(row_keys(local))
        return ORIGINAL_SAFE(local)

    def eigh_wrapper(local: torch.Tensor, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (512, 512):
            certificate_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    sub._lapack_even_safe_solver = safe_wrapper
    torch.linalg.eigh = eigh_wrapper
    try:
        output = parent(data, fast)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
    unknown = [
        key for key in (*hard_keys, *certificate_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped repair rows: {unknown[:2]}")
    parent_record = checked(data, output)
    parent_record["hard_fallback_indices"] = sorted(
        {index_by_key[key] for key in hard_keys}
    )
    parent_record["outer_certificate_indices"] = sorted(
        {index_by_key[key] for key in certificate_keys}
    )
    parent_record["outer_certificate_risk_ranks_1based"] = {
        str(index): int(risk_rank[index].item()) + 1
        for index in parent_record["outer_certificate_indices"]
    }
    del risk_rank
    if not parent_record["passed"]:
        parent_record["failure_distribution"] = failure_distribution(
            data, output
        )
    else:
        parent_record["failure_distribution"] = None
    del output
    return {"raw": raw_record, "parent": parent_record}


def mask_parity(production: dict, candidate: dict) -> dict:
    return {
        "risk_top16_equal": (
            production["raw"]["risk_top16_indices"]
            == candidate["raw"]["risk_top16_indices"]
        ),
        "hard_fallback_equal": (
            production["parent"]["hard_fallback_indices"]
            == candidate["parent"]["hard_fallback_indices"]
        ),
        "outer_certificate_equal": (
            production["parent"]["outer_certificate_indices"]
            == candidate["parent"]["outer_certificate_indices"]
        ),
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired_parent(data: torch.Tensor, fast, pairs: int = 32) -> dict:
    functions = {
        "production": lambda: parent(data, ORIGINAL_FAST),
        "candidate": lambda: parent(data, fast),
    }
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = ("production", "candidate")
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
        print(
            f"parent pair={index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def paired_stage(data: torch.Tensor, fast, pairs: int = 8) -> dict:
    functions = {
        "production": lambda: ORIGINAL_FAST(data, return_risk=True),
        "candidate": lambda: fast(data, return_risk=True),
    }
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = ("production", "candidate")
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write_result(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    watchdog("startup")
    result = {
        "experiment": "E760 LAPACK-even repeated local RR ownership",
        "submission_sha256": EXPECTED_HASH,
        "environment": environment(),
        "standard_cases": [],
        "broad_cases": {},
        "stage8": None,
        "parent32": None,
        "decision": "RUNNING",
    }
    actual = None
    candidate_names = (
        "A_rank64",
        "B_skip_base_rr",
        "C_rank64_plus_risk32_rank96",
    )
    standard_safe = {name: True for name in candidate_names}
    for rotation in (None, *STANDARD_ROTATIONS):
        data, declared = matrix_for(rotation)
        if rotation is None:
            actual = data
        production = audit(data, ORIGINAL_FAST)
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "production": production,
            "variants": {},
        }
        for name in candidate_names:
            candidate = audit(data, FAST_VARIANTS[name])
            parity = mask_parity(production, candidate)
            safe = bool(
                candidate["raw"]["finite"]
                and candidate["parent"]["passed"]
                and all(parity.values())
            )
            row["variants"][name] = {
                "audit": candidate,
                "mask_parity": parity,
                "safe": safe,
            }
            standard_safe[name] &= safe
            distribution = candidate["parent"]["failure_distribution"]
            print(
                f"rotation={rotation} {name} "
                f"strict={candidate['parent']['passed']} "
                f"masks={all(parity.values())} safe={safe} "
                f"failure={None if distribution is None else distribution['classification']}",
                flush=True,
            )
        result["standard_cases"].append(row)
        watchdog(f"standard_{rotation}")
        write_result(result)
        if rotation is not None:
            del data

    result["standard_safe"] = standard_safe
    # B's failure distribution supplies the ownership lower bound.  Candidate
    # C implements the narrow useful interpretation: rank64 remains the base
    # owner, while only risk-top32 retains rank96 before outer rank128.
    b_actual = result["standard_cases"][0]["variants"][
        "B_skip_base_rr"
    ]["audit"]["parent"].get("failure_distribution")
    result["selective_C_feasibility"] = {
        "implemented": True,
        "candidate": "C_rank64_plus_risk32_rank96",
        "reason": (
            "skip-base parent has no row-level failure distribution"
            if b_actual is None
            else (
                f"skip-base leaves {b_actual['eigen_failed_count']}/640 eigen-failing "
                f"and {b_actual['orth_failed_count']}/640 orth-failing rows; a risk "
                "threshold cannot skip base spectral rotation wholesale; C instead "
                "retains rank96 only on risk-top32 and rank64 on the remaining rows"
            )
        ),
        "minimum_missing_ownership": (
            "per-row local spectral rotation before the outer top16 repair"
        ),
    }

    broad_safe = {}
    for name in ("A_rank64", "C_rank64_plus_risk32_rank96"):
        rows = []
        result["broad_cases"][name] = rows
        if standard_safe[name]:
            for rotation in BROAD_ROTATIONS:
                data, declared = matrix_for(rotation)
                production = audit(data, ORIGINAL_FAST)
                candidate = audit(data, FAST_VARIANTS[name])
                parity = mask_parity(production, candidate)
                safe = bool(
                    candidate["raw"]["finite"]
                    and candidate["parent"]["passed"]
                    and all(parity.values())
                )
                row = {
                    "rotation": rotation,
                    "declared_seed": declared,
                    "production": production,
                    "candidate": candidate,
                    "mask_parity": parity,
                    "safe": safe,
                }
                rows.append(row)
                print(
                    f"broad {name} rotation={rotation} strict="
                    f"{candidate['parent']['passed']} "
                    f"masks={all(parity.values())} safe={safe}",
                    flush=True,
                )
                watchdog(f"broad_{name}_{rotation}")
                write_result(result)
                del data
                if not safe:
                    break
        broad_safe[name] = bool(
            standard_safe[name]
            and len(rows) == len(BROAD_ROTATIONS)
            and all(row["safe"] for row in rows)
        )
    result["broad_safe"] = broad_safe
    selected = next(
        (
            name for name in (
                "A_rank64", "C_rank64_plus_risk32_rank96"
            )
            if broad_safe[name]
        ),
        None,
    )
    result["selected_variant"] = selected
    if selected is not None:
        assert actual is not None
        result["stage8"] = paired_stage(
            actual, FAST_VARIANTS[selected], 8
        )
        if result["stage8"]["median_paired_saving_ms"] >= 0.35:
            result["parent32"] = paired_parent(
                actual, FAST_VARIANTS[selected], 32
            )
    timing = result["parent32"]
    go = bool(
        selected is not None
        and timing is not None
        and timing["median_paired_saving_ms"] >= 0.5
        and timing["candidate_wins"] >= 20
    )
    result["gates"] = {
        "A_actual_plus_4_strict_finite_mask_parity": standard_safe["A_rank64"],
        "C_actual_plus_4_strict_finite_mask_parity": standard_safe[
            "C_rank64_plus_risk32_rank96"
        ],
        "selected_at_least_16_additional_rotations": selected is not None,
        "stage8_saving_at_least_0_35_ms": bool(
            result["stage8"] is not None
            and result["stage8"]["median_paired_saving_ms"] >= 0.35
        ),
        "parent_saving_at_least_0_5_ms": bool(
            timing is not None
            and timing["median_paired_saving_ms"] >= 0.5
        ),
        "parent_wins_at_least_20_of_32": bool(
            timing is not None and timing["candidate_wins"] >= 20
        ),
        "no_new_fallback_or_repair_masks": bool(
            selected is not None
        ),
    }
    result["b200_fixed_block_assessment"] = {
        "base_rank96": (
            "the eig core already uses owned single-CTA _small_n96_eigh; "
            "selection/pack is the real fusion target"
        ),
        "base_select_pack_profile": {
            "latency_ms": 0.972,
            "launches": 8,
            "gross_traffic_gb": 5.25,
            "single_cta_estimated_saving_ms": [0.60, 0.75],
            "single_cta_traffic_saving_gb": 4.28
        },
        "base_rotate_order_profile": {
            "latency_ms": 0.90,
            "gross_traffic_gb": 3.21,
            "single_cta_estimated_saving_ms": [0.4, 0.6],
            "single_cta_traffic_saving_gb": 1.84
        },
        "outer_rank128": (
            "already uses the owned fixed-block _e196_lapack_n128_leaf_eigh "
            "on only 16 rows"
        ),
        "outer_in_place_opportunity": {
            "full_vector_clone_ms": 0.205,
            "full_vector_clone_traffic_gb": 1.34,
            "residual_top128_pack_estimated_saving_ms": [0.03, 0.06]
        },
        "fusion_candidate": (
            "fuse top-k gather, projected symmetrization, fixed-block eigensolve, "
            "and scatter only if one CTA can retain the selected block; do not "
            "translate the full 512xrank GEMMs mechanically"
        ),
        "ownership_conclusion": (
            "outer top16 is a tail repair, not a replacement for every-row base RR"
        ),
        "keep_on_tensor_cores": [
            "base data@q and q.T@Aq",
            "outer A@Q and rank128 projected GEMM",
            "full512 Newton GEMMs"
        ],
        "do_not_mechanically_rewrite": (
            "_e196 rank128 compact-WY: prior direct single-CTA replay was "
            "2.65ms versus 0.95ms and failed orthogonality"
        )
    }
    result["decision"] = "GO" if go else "NO_GO"
    result["production_identity_restored"] = bool(
        sub._lapack_even_fast_solver is ORIGINAL_FAST
        and sub._lapack_even_safe_solver is ORIGINAL_SAFE
        and torch.linalg.eigh is ORIGINAL_EIGH
    )
    result["submission_sha256_at_finish"] = source_hash()
    write_result(result)
    print(json.dumps({
        "standard_safe": standard_safe,
        "broad_safe": broad_safe,
        "parent32": timing,
        "decision": result["decision"],
        "submission_sha256_at_finish": result["submission_sha256_at_finish"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
