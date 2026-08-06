"""Guard band orthogonality race misses with an exact risk-row fallback."""

from __future__ import annotations

from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e748_production_nondeterminism as e748
from utils import clear_l2_cache


EXPECTED_HASH = e748.EXPECTED_HASH
OUTPUT = ROOT / "results/e752_band_exact_risk_fallback.json"
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
COUNTEREXAMPLE_REPEATS = 12
BAND_ONLY_REPEATS = 12
ORIGINAL_SCHEDULED = sub._mixed512_eigh_scheduled
RISK_THRESHOLD = 1.0
_CAPTURE_RISK = False
_RISK_RECORDS: list[dict] = []


def _e752_record_band_risk(
    risk: torch.Tensor, score: torch.Tensor
) -> None:
    if not _CAPTURE_RISK:
        return
    local = [
        int(value)
        for value in torch.nonzero(risk)[:, 0].cpu().tolist()
    ]
    _RISK_RECORDS.append({
        "risk_local_indices": local,
        "risk_count": len(local),
        "score_max": float(score.amax().item()),
        "scores_above_one": [
            {
                "local_index": int(index),
                "score": float(score[index].item()),
            }
            for index in torch.nonzero(score > 1.0)[:, 0].cpu().tolist()
        ],
    })


def build_candidate():
    source = inspect.getsource(ORIGINAL_SCHEDULED).replace(
        "def _mixed512_eigh_scheduled(",
        "def e752_mixed512_eigh_scheduled(",
        1,
    )
    threshold = "        band_risk = band_score > 100.0\n"
    replacement = (
        "        band_risk = band_score > 1.0\n"
        "        _e752_record_band_risk(band_risk, band_score)\n"
    )
    fallback = """            safe_vectors, safe_values = _mixed512_safe_native_band(
                band_input[band_risk].contiguous()
            )
"""
    exact = """            safe_values, safe_vectors = torch.linalg.eigh(
                band_input[band_risk].contiguous()
            )
"""
    if source.count(threshold) != 1 or source.count(fallback) != 1:
        raise RuntimeError("mixed512 band guard anchors changed")
    source = source.replace(threshold, replacement, 1)
    source = source.replace(fallback, exact, 1)
    namespace = dict(sub.__dict__)
    namespace["_e752_record_band_risk"] = _e752_record_band_risk
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e752_mixed512_eigh_scheduled"], source


CANDIDATE_SCHEDULED, CANDIDATE_SOURCE = build_candidate()


@contextmanager
def candidate_enabled(enabled: bool, capture_risk: bool = False):
    global _CAPTURE_RISK
    previous_capture = _CAPTURE_RISK
    _RISK_RECORDS.clear()
    _CAPTURE_RISK = capture_risk
    sub._mixed512_eigh_scheduled = (
        CANDIDATE_SCHEDULED if enabled else ORIGINAL_SCHEDULED
    )
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL_SCHEDULED
        _CAPTURE_RISK = previous_capture


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool, capture_risk: bool = False):
    with candidate_enabled(candidate, capture_risk):
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        records = [dict(record) for record in _RISK_RECORDS]
    if capture_risk and len(records) != 1:
        raise RuntimeError(f"expected one band risk record, got {len(records)}")
    return output, (records[0] if records else None)


def route_indices(matrix: torch.Tensor, name: str) -> list[int]:
    mask = sub.mixed_profile_masks(matrix)[name]
    return [
        int(value)
        for value in torch.nonzero(mask)[:, 0].cpu().tolist()
    ]


def globalize_risk(record: dict, band_indices: list[int]) -> dict:
    result = dict(record)
    result["risk_global_indices"] = [
        band_indices[index] for index in record["risk_local_indices"]
    ]
    result["scores_above_one"] = [
        {
            **row,
            "global_index": band_indices[row["local_index"]],
        }
        for row in record["scores_above_one"]
    ]
    return result


def checked(data: torch.Tensor, output) -> dict:
    checker = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": checker,
        "finite": finite,
        "passed": bool(checker[0] and finite),
    }


@torch.no_grad()
def candidate_band_only(
    data: torch.Tensor, global_indices: list[int]
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _, output = sub._mixed512_owned_exact_packed(data[:0], data, 0)
        risk, score = e748.band_risk(data, output)
        fast_check = checked(data, output)
        vectors, values = output
        if bool(risk.any().item()):
            exact_values, exact_vectors = torch.linalg.eigh(
                data[risk].contiguous()
            )
            vectors = vectors.clone()
            values = values.clone()
            vectors[risk] = exact_vectors
            values[risk] = exact_values
        repaired = (vectors, values)
        repaired_check = checked(data, repaired)
        local = [
            int(value)
            for value in torch.nonzero(risk)[:, 0].cpu().tolist()
        ]
        record = {
            "risk_local_indices": local,
            "risk_global_indices": [global_indices[index] for index in local],
            "score_max": float(score.amax().item()),
            "fast_check_before_exact_fallback": fast_check,
            "candidate_check": repaired_check,
        }
        return repaired, record
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(old, new, pairs: int) -> dict:
    for function in (old, new, new, old):
        output, _ = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
        e748.watchdog(f"parent32_{index + 1}")
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def write(result: dict) -> None:
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main() -> None:
    e748.watchdog("start")
    result = {
        "experiment": "E752 band score1 exact risk-row fallback",
        "submission_sha256": EXPECTED_HASH,
        "environment": e748.environment(),
        "submission_modified": False,
        "risk_threshold": RISK_THRESHOLD,
        "fallback": "torch.linalg.eigh on band_risk rows",
        "static_scope": {
            "threshold_1_present": "band_score > 1.0" in CANDIDATE_SOURCE,
            "threshold_100_absent": "band_score > 100.0" not in CANDIDATE_SOURCE,
            "exact_fallback_present": (
                "safe_values, safe_vectors = torch.linalg.eigh"
                in CANDIDATE_SOURCE
            ),
            "cluster2_fallback_absent": (
                "safe_vectors, safe_values = _mixed512_safe_native_band"
                not in CANDIDATE_SOURCE
            ),
        },
        "counterexample_runs": [],
        "band_only_runs": [],
        "seed_screen": [],
        "parent32": None,
        "decision": "RUNNING",
    }
    if not all(result["static_scope"].values()):
        result["decision"] = "NO_GO_STATIC_SCOPE"
        write(result)
        return

    counterexample, declared = e748.matrix_for_counterexample()
    result["counterexample_declared_seed"] = declared
    counter_band_indices = route_indices(counterexample, "band")
    for iteration in range(COUNTEREXAMPLE_REPEATS):
        disturbance = e748.disturb(iteration)
        output, risk = parent(counterexample, True, True)
        check = checked(counterexample, output)
        row = {
            "iteration": iteration,
            "disturbance": disturbance,
            "check": check,
            "risk": globalize_risk(risk, counter_band_indices),
        }
        result["counterexample_runs"].append(row)
        print(
            f"counter {iteration:02d} pass={check['passed']} "
            f"risk={row['risk']['risk_global_indices']} "
            f"score={row['risk']['score_max']:.3f}",
            flush=True,
        )
        del output
        e748.watchdog(f"counter_{iteration}")
        if not check["passed"]:
            result["decision"] = "NO_GO_COUNTEREXAMPLE"
            result["submission_sha256_at_finish"] = e748.source_hash()
            write(result)
            return
        write(result)

    band_data = counterexample[
        torch.tensor(counter_band_indices, device=counterexample.device)
    ].contiguous()
    for iteration in range(BAND_ONLY_REPEATS):
        disturbance = e748.disturb(COUNTEREXAMPLE_REPEATS + iteration)
        output, record = candidate_band_only(
            band_data, counter_band_indices
        )
        row = {
            "iteration": iteration,
            "disturbance": disturbance,
            **record,
        }
        result["band_only_runs"].append(row)
        print(
            f"band {iteration:02d} pass={record['candidate_check']['passed']} "
            f"fast={record['fast_check_before_exact_fallback']['passed']} "
            f"risk={record['risk_global_indices']} "
            f"score={record['score_max']:.3f}",
            flush=True,
        )
        del output
        e748.watchdog(f"band_{iteration}")
        if not record["candidate_check"]["passed"]:
            result["decision"] = "NO_GO_BAND_ONLY"
            result["submission_sha256_at_finish"] = e748.source_hash()
            write(result)
            return
    write(result)

    actual = None
    for rotation in (None, *STANDARD_ROTATIONS):
        if rotation is None:
            matrix, local_declared = e748.generate_input(
                640,
                512,
                2,
                e748.benchmark_input_seed(e748.DECLARED_SEED),
                "mixed",
            ), e748.DECLARED_SEED
            actual = matrix
        else:
            local_declared = e748._combine(e748.DECLARED_SEED, rotation)
            matrix = e748.generate_input(
                640,
                512,
                2,
                e748.benchmark_input_seed(local_declared),
                "mixed",
            )
        band_indices = route_indices(matrix, "band")
        output, risk = parent(matrix, True, True)
        check = checked(matrix, output)
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "rotation": rotation,
            "declared_seed": local_declared,
            "band_count": len(band_indices),
            "check": check,
            "risk": globalize_risk(risk, band_indices),
        }
        result["seed_screen"].append(row)
        print(
            f"screen {row['label']} pass={check['passed']} "
            f"risk={row['risk']['risk_global_indices']} "
            f"score={row['risk']['score_max']:.3f}",
            flush=True,
        )
        del output
        e748.watchdog(f"screen_{row['label']}")
        if rotation is not None:
            del matrix
        if not check["passed"]:
            result["decision"] = "NO_GO_SEED_SCREEN"
            result["submission_sha256_at_finish"] = e748.source_hash()
            write(result)
            return

    result["parent32"] = paired(
        lambda: parent(actual, False, False),
        lambda: parent(actual, True, False),
        32,
    )
    result["summary"] = {
        "counterexample_passes": sum(
            row["check"]["passed"] for row in result["counterexample_runs"]
        ),
        "counterexample_risk_patterns": [
            row["risk"]["risk_global_indices"]
            for row in result["counterexample_runs"]
        ],
        "band_only_passes": sum(
            row["candidate_check"]["passed"]
            for row in result["band_only_runs"]
        ),
        "band_only_fast_failures": sum(
            not row["fast_check_before_exact_fallback"]["passed"]
            for row in result["band_only_runs"]
        ),
    }
    actual_row = result["seed_screen"][0]
    result["gates"] = {
        "counterexample_12_of_12_strict": (
            result["summary"]["counterexample_passes"] == 12
        ),
        "band_only_12_of_12_strict": (
            result["summary"]["band_only_passes"] == 12
        ),
        "actual_plus_standard4_strict": all(
            row["check"]["passed"] for row in result["seed_screen"]
        ),
        "actual_risk_mask_empty": actual_row["risk"]["risk_count"] == 0,
        "parent_median_overhead_at_most_0_05_ms": (
            result["parent32"]["median_paired_saving_ms"] >= -0.05
        ),
        "parent_candidate_wins_at_least_12_of_32": (
            result["parent32"]["candidate_wins"] >= 12
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    e748.watchdog("finish")
    result["submission_sha256_at_finish"] = e748.source_hash()
    write(result)
    print(json.dumps({
        "decision": result["decision"],
        "summary": result["summary"],
        "seed_risks": {
            row["label"]: row["risk"]["risk_global_indices"]
            for row in result["seed_screen"]
        },
        "parent_saving_ms": result["parent32"][
            "median_paired_saving_ms"
        ],
        "parent_wins": result["parent32"]["candidate_wins"],
        "gates": result["gates"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
