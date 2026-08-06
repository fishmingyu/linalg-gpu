"""Audit replacing the CQR immediately before authoritative complete QR."""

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


EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
ROTATIONS = (17, 5907, 99173, 20260703)
CASES = {
    "pure_dense1024": (75342, 2, "dense"),
    "nearrank1024": (770005, 0, "nearrank"),
}
ORIGINAL_FINISH = sub._asymmetric_split_finish
ORIGINAL_CERTIFICATE = sub._certify_eigh_output
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def build_candidate(name: str, shapes: tuple[tuple[int, int], ...]):
    source = inspect.getsource(ORIGINAL_FINISH).replace(
        "def _asymmetric_split_finish(",
        f"def {name}(",
        1,
    )
    old = """            if (iteration + 1) % reorthogonalize_every == 0:
                low = orthogonalize_fn(
                    low,
                    passes=1,
                    ridge=1.0e-6,
                    final_ridge=1.0e-8,
                    inverse_precision="highest",
                )
            else:
                normalize_columns_(low)
"""
    shape_test = " or ".join(
        f"(low.shape[-2] == {rows} and low.shape[-1] == {rank})"
        for rows, rank in shapes
    )
    new = f'''            if (iteration + 1) % reorthogonalize_every == 0:
                if (
                    complete_qr
                    and iteration + 1 == range_iterations
                    and ({shape_test})
                ):
                    normalize_columns_(low)
                else:
                    low = orthogonalize_fn(
                        low,
                        passes=1,
                        ridge=1.0e-6,
                        final_ridge=1.0e-8,
                        inverse_precision="highest",
                    )
            else:
                normalize_columns_(low)
'''
    if source.count(old) != 1:
        raise RuntimeError("asymmetric low-range checkpoint block changed")
    namespace = dict(sub.__dict__)
    exec(source.replace(old, new, 1), namespace)
    return namespace[name]


CANDIDATE_FINISHES = {
    "all": build_candidate(
        "e710_skip_all_final_cqr",
        ((1024, 512), (512, 256), (768, 384)),
    ),
    "root_and_nearrank": build_candidate(
        "e710_skip_root_and_nearrank_final_cqr",
        ((1024, 512), (768, 384)),
    ),
    "child_and_nearrank": build_candidate(
        "e710_skip_child_and_nearrank_final_cqr",
        ((512, 256), (768, 384)),
    ),
    "nearrank_only": build_candidate(
        "e710_skip_nearrank_final_cqr",
        ((768, 384),),
    ),
}


@contextmanager
def patched(mode: str):
    sub._asymmetric_split_finish = (
        ORIGINAL_FINISH if mode == "production" else CANDIDATE_FINISHES[mode]
    )
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def matrix_for(case: str, rotation: int | None = None) -> torch.Tensor:
    seed, condition, structure = CASES[case]
    declared = seed if rotation is None else _combine(seed, rotation)
    return generate_input(
        60,
        1024,
        condition,
        benchmark_input_seed(declared),
        structure,
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def audited_parent(data: torch.Tensor, mode: str) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")
    certificate_keys: list[tuple[float, float, float]] = []
    outside_keys: list[tuple[float, float, float]] = []
    state = {"in_certificate": False, "certificate_calls": 0}

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            target = certificate_keys if state["in_certificate"] else outside_keys
            target.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    def certificate_wrapper(*args, **kwargs):
        state["certificate_calls"] += 1
        previous = state["in_certificate"]
        state["in_certificate"] = True
        try:
            return ORIGINAL_CERTIFICATE(*args, **kwargs)
        finally:
            state["in_certificate"] = previous

    with patched(mode):
        torch.linalg.eigh = eigh_wrapper
        sub._certify_eigh_output = certificate_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            sub._certify_eigh_output = ORIGINAL_CERTIFICATE
            torch.linalg.eigh = ORIGINAL_EIGH

    unknown = [
        key
        for key in (*certificate_keys, *outside_keys)
        if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact-repair rows: {unknown[:2]}")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "certificate_calls": state["certificate_calls"],
        "certificate_repair_indices": sorted(
            {index_by_key[key] for key in certificate_keys}
        ),
        "outside_certificate_exact_indices": sorted(
            {index_by_key[key] for key in outside_keys}
        ),
    }
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, mode: str):
    with patched(mode):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(data: torch.Tensor, mode: str) -> dict:
    production = lambda: parent(data, "production")
    candidate = lambda: parent(data, mode)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(32):
        functions = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": 32,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "complete-QR skip immediately preceding final CQR",
        "transition": {
            "previous_sha256": "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5",
            "current_sha256": EXPECTED_HASH,
            "integrated": ["E692", "E708"],
        },
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "scope": {
            "change": "replace only the final low CQR before complete QR with column normalization",
            "retained": [
                "all earlier CQR checkpoints",
                "all Householder complete-QR factor/replay work",
                "leaf and full-output Newton corrections",
                "Rayleigh/boundary repairs and outer certificates",
            ],
        },
        "attribution_screen": {},
        "cases": {},
    }
    # The broad variant exposed a pure rotation-17 failure.  Attribute it
    # between the root and child complete-QR sites, then validate the largest
    # safe shared variant across the full actual+4 campaign.
    screen_data = matrix_for("pure_dense1024", 17)
    screen_production = audited_parent(screen_data, "production")
    selected = None
    for mode in (
        "all",
        "root_and_nearrank",
        "child_and_nearrank",
        "nearrank_only",
    ):
        candidate = audited_parent(screen_data, mode)
        masks_equal = bool(
            candidate["certificate_repair_indices"]
            == screen_production["certificate_repair_indices"]
            and candidate["outside_certificate_exact_indices"]
            == screen_production["outside_certificate_exact_indices"]
            and candidate["certificate_calls"]
            == screen_production["certificate_calls"]
        )
        safe = bool(
            candidate["checker"][0] and candidate["finite"] and masks_equal
        )
        result["attribution_screen"][mode] = {
            "candidate": candidate,
            "repair_masks_equal": masks_equal,
            "safe": safe,
        }
        print(
            f"screen mode={mode} strict={candidate['checker'][0]} "
            f"finite={candidate['finite']} masks_equal={masks_equal}",
            flush=True,
        )
        if selected is None and safe:
            selected = mode
    del screen_data
    if selected is None:
        raise RuntimeError("no safe attribution variant")
    result["selected_mode"] = selected
    affected = {
        "all": [
            "pure root n1024/r512",
            "pure child n512/r256",
            "nearrank positive n768/r384",
        ],
        "root_and_nearrank": [
            "pure root n1024/r512",
            "nearrank positive n768/r384",
        ],
        "child_and_nearrank": [
            "pure child n512/r256",
            "nearrank positive n768/r384",
        ],
        "nearrank_only": ["nearrank positive n768/r384"],
    }
    result["scope"]["affected_complete_qr_shapes"] = affected[selected]
    all_safe = True
    for case in CASES:
        actual = matrix_for(case)
        rows = []
        case_safe = True
        for rotation in (None, *ROTATIONS):
            data = actual if rotation is None else matrix_for(case, rotation)
            production = audited_parent(data, "production")
            candidate = audited_parent(data, selected)
            masks_equal = bool(
                candidate["certificate_repair_indices"]
                == production["certificate_repair_indices"]
                and candidate["outside_certificate_exact_indices"]
                == production["outside_certificate_exact_indices"]
                and candidate["certificate_calls"]
                == production["certificate_calls"]
            )
            safe = bool(
                production["checker"][0]
                and production["finite"]
                and candidate["checker"][0]
                and candidate["finite"]
                and masks_equal
            )
            row = {
                "label": "actual" if rotation is None else f"rotation_{rotation}",
                "production": production,
                "candidate": candidate,
                "repair_masks_equal": masks_equal,
                "safe": safe,
            }
            rows.append(row)
            case_safe = case_safe and safe
            print(
                f"{case} {row['label']} strict={candidate['checker'][0]} "
                f"finite={candidate['finite']} masks_equal={masks_equal} "
                f"repair={production['certificate_repair_indices']}/"
                f"{candidate['certificate_repair_indices']}",
                flush=True,
            )
            if rotation is not None:
                del data
        timing = paired(actual, selected)
        result["cases"][case] = {
            "checks": rows,
            "strict_finite_repair_masks_equal": case_safe,
            "parent32": timing,
            "gate": bool(
                case_safe
                and timing["median_paired_saving_ms"] >= 0.3
                and timing["candidate_wins"] >= 20
            ),
        }
        all_safe = all_safe and case_safe
        del actual

    result["gates"] = {
        "both_routes_actual_plus_4_safe": all_safe,
        "pure_parent_at_least_0_3_ms_and_20_wins": result["cases"][
            "pure_dense1024"
        ]["gate"],
        "nearrank_parent_at_least_0_3_ms_and_20_wins": result["cases"][
            "nearrank1024"
        ]["gate"],
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e710_complete_qr_skip_final_cqr.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "selected_mode": selected,
        "pure_saving_ms": result["cases"]["pure_dense1024"]["parent32"][
            "median_paired_saving_ms"
        ],
        "pure_wins": result["cases"]["pure_dense1024"]["parent32"][
            "candidate_wins"
        ],
        "nearrank_saving_ms": result["cases"]["nearrank1024"]["parent32"][
            "median_paired_saving_ms"
        ],
        "nearrank_wins": result["cases"]["nearrank1024"]["parent32"][
            "candidate_wins"
        ],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
