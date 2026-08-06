"""E767 LAPACK-even outer fresh-output writeback ownership audit."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
RESULT_PATH = ROOT / "results/e767_lapack_outer_fresh_writeback.json"
LOG_PATH = ROOT / "results/e767_lapack_outer_fresh_writeback.log"
DECLARED_SEED = 780001
STANDARD_ROTATIONS = (17, 5907, 99173, 20260703)
EXTRA_ROTATIONS = (
    1, 2, 3, 5, 7, 11, 13, 31,
    41, 42, 97, 127, 257, 313, 509, 1021,
)
ORIGINAL_GUARDED = sub._lapack_even_guarded_fast
ORIGINAL_FAST = sub._lapack_even_fast_solver
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh
LOG_LINES: list[str] = []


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


def emit(message: str) -> None:
    print(message, flush=True)
    LOG_LINES.append(message)


def write_log() -> None:
    LOG_PATH.write_text("\n".join(LOG_LINES) + "\n")


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


def build_candidate():
    source = inspect.getsource(ORIGINAL_GUARDED).replace(
        "def _lapack_even_guarded_fast(",
        "def e767_lapack_even_guarded_fast_fresh_writeback(",
        1,
    )
    anchor = '''    vectors = vectors.clone()
    values = values.clone()
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
'''
    replacement = '''    # The base solver returns fresh q/values owned only by this frame.
    # Write the unique top16 rows back directly before the authoritative
    # full-batch Newton product allocates its final vector output.
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
'''
    if source.count(anchor) != 1:
        raise RuntimeError("fresh writeback anchor changed")
    source = source.replace(anchor, replacement, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e767_lapack_even_guarded_fast_fresh_writeback"], source


CANDIDATE_GUARDED, CANDIDATE_SOURCE = build_candidate()


def static_alias_audit() -> dict:
    guarded_source = inspect.getsource(ORIGINAL_GUARDED)
    fast_source = inspect.getsource(ORIGINAL_FAST)
    manual_source = inspect.getsource(sub.lapack_even_manual)
    custom_source = inspect.getsource(sub.custom_kernel)
    checks = {
        "production_has_exact_clone_pair_once": (
            guarded_source.count(
                "    vectors = vectors.clone()\n    values = values.clone()\n"
            )
            == 1
        ),
        "candidate_removes_exact_clone_pair": (
            "    vectors = vectors.clone()\n    values = values.clone()\n"
            not in CANDIDATE_SOURCE
        ),
        "candidate_retains_unique_topk_indices": (
            "row_indices = risk[:, 1].topk(repair_rows).indices"
            in CANDIDATE_SOURCE
        ),
        "candidate_retains_both_writebacks": (
            "vectors[row_indices] = local_vectors" in CANDIDATE_SOURCE
            and "values[row_indices] = local_values" in CANDIDATE_SOURCE
        ),
        "candidate_retains_post_writeback_newton_allocation": (
            "vectors = vectors @ gram" in CANDIDATE_SOURCE
        ),
        "fast_directly_returns_manual_fresh_result": (
            "return lapack_even_manual(" in fast_source
        ),
        "manual_constructs_q_storage": "q = torch.empty_like(data)" in manual_source,
        "manual_final_gather_rebinds_q": (
            "q = q.gather(2, order[:, None, :].expand(-1, n, -1))"
            in manual_source
        ),
        "outer_has_single_custom_route_consumer": (
            custom_source.count("_lapack_even_guarded_fast(data)") == 1
        ),
    }
    return {
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "line_anchors": {
            "guarded": inspect.getsourcelines(ORIGINAL_GUARDED)[1],
            "fast": inspect.getsourcelines(ORIGINAL_FAST)[1],
            "manual": inspect.getsourcelines(sub.lapack_even_manual)[1],
        },
        "ownership_reasoning": [
            "fast result is assigned to local vectors/values only",
            "advanced indexing local_vectors/local_values allocates independent copies",
            "topk row_indices are unique by construction",
            "values fast storage is returned after direct disjoint-row writeback",
            "vectors fast storage is consumed by Newton and replaced by a new GEMM output",
        ],
    }


@torch.no_grad()
def runtime_alias_audit(data: torch.Tensor) -> dict:
    record = {}

    def recording_fast(*args, **kwargs):
        output = ORIGINAL_FAST(*args, **kwargs)
        vectors, values, risk = output
        row_indices = risk[:, 1].topk(min(data.shape[0], 16)).indices
        record.update(
            {
                "fast_vectors_ptr": vectors.data_ptr(),
                "fast_values_ptr": values.data_ptr(),
                "fast_vectors_base_is_none": vectors._base is None,
                "fast_values_base_is_none": values._base is None,
                "row_indices_count": int(row_indices.numel()),
                "row_indices_unique_count": int(row_indices.unique().numel()),
            }
        )
        return output

    globals_dict = CANDIDATE_GUARDED.__globals__
    previous = globals_dict["_lapack_even_fast_solver"]
    globals_dict["_lapack_even_fast_solver"] = recording_fast
    try:
        output = CANDIDATE_GUARDED(data)
    finally:
        globals_dict["_lapack_even_fast_solver"] = previous
    vectors, values = output
    record.update(
        {
            "returned_vectors_ptr": vectors.data_ptr(),
            "returned_values_ptr": values.data_ptr(),
            "values_reuses_fast_storage": (
                values.data_ptr() == record["fast_values_ptr"]
            ),
            "vectors_newton_rebinds_storage": (
                vectors.data_ptr() != record["fast_vectors_ptr"]
            ),
            "row_indices_all_unique": (
                record["row_indices_count"]
                == record["row_indices_unique_count"]
            ),
            "finite": bool(
                torch.isfinite(vectors).all().item()
                and torch.isfinite(values).all().item()
            ),
        }
    )
    del output
    record["passed"] = bool(
        record["values_reuses_fast_storage"]
        and record["vectors_newton_rebinds_storage"]
        and record["row_indices_all_unique"]
        and record["finite"]
    )
    return record


@contextmanager
def patched_guarded(candidate: bool):
    if candidate:
        sub._lapack_even_guarded_fast = CANDIDATE_GUARDED
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL_GUARDED


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched_guarded(candidate):
        return sub.custom_kernel(data)


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def audit(data: torch.Tensor, candidate: bool) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    hard_keys = []
    exact_keys = []

    def safe_wrapper(local: torch.Tensor):
        hard_keys.extend(row_keys(local))
        return ORIGINAL_SAFE(local)

    def eigh_wrapper(local: torch.Tensor, *args, **kwargs):
        if local.ndim == 3 and local.shape[-2:] == (512, 512):
            exact_keys.extend(row_keys(local))
        return ORIGINAL_EIGH(local, *args, **kwargs)

    guarded = CANDIDATE_GUARDED if candidate else ORIGINAL_GUARDED
    globals_dict = guarded.__globals__
    old_safe = globals_dict["_lapack_even_safe_solver"]
    globals_dict["_lapack_even_safe_solver"] = safe_wrapper
    torch.linalg.eigh = eigh_wrapper
    try:
        output = parent(data, candidate)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        globals_dict["_lapack_even_safe_solver"] = old_safe
    check = check_implementation(data, output)
    unknown = [
        key for key in (*hard_keys, *exact_keys) if key not in index_by_key
    ]
    if unknown:
        raise RuntimeError(f"unmapped exact rows: {unknown[:2]}")
    result = {
        "checker": list(check),
        "strict": bool(check[0]),
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
        "hard_fallback_indices": sorted(
            {index_by_key[key] for key in hard_keys}
        ),
        "outer_exact_indices": sorted(
            {index_by_key[key] for key in exact_keys}
        ),
    }
    del output
    return result


def mask_parity(production: dict, candidate: dict) -> dict:
    return {
        "hard_fallback_equal": (
            production["hard_fallback_indices"]
            == candidate["hard_fallback_indices"]
        ),
        "outer_exact_equal": (
            production["outer_exact_indices"]
            == candidate["outer_exact_indices"]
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


def paired(functions: dict, pairs: int, label: str) -> dict:
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair_index in range(pairs):
        order = ("production", "candidate")
        if pair_index & 1:
            order = tuple(reversed(order))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        emit(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} saving={saving:+.6f}"
        )
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main() -> None:
    watchdog("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")
    discarded_prior = None
    if RESULT_PATH.exists():
        prior = json.loads(RESULT_PATH.read_text())
        discarded_prior = {
            "reason": (
                "external e765_full13 PID4186709 contaminated GPU0 for "
                "approximately 14 seconds; parent stopped it"
            ),
            "stage12": prior.get("stage12"),
            "parent20": prior.get("parent20"),
            "discarded": True,
        }
        emit("discarding prior stage/parent timing due external PID4186709")
    result = {
        "experiment": "E767 LAPACK outer fresh-output writeback",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_modified": False,
        "environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "current_stream": current_stream,
            "default_stream": default_stream,
            "foreign_processes": foreign,
        },
        "secondary_streams": False,
        "static_alias_audit": static_alias_audit(),
        "discarded_contaminated_timing": discarded_prior,
        "exclusivity_checks": {"start": foreign},
    }
    actual, declared = matrix_for()
    result["declared_seed"] = declared
    result["runtime_alias_audit"] = runtime_alias_audit(actual)

    production_output = ORIGINAL_GUARDED(actual)
    candidate_output = CANDIDATE_GUARDED(actual)
    result["actual_direct_equivalence"] = {
        "vectors_bitwise_equal": bool(
            torch.equal(production_output[0], candidate_output[0])
        ),
        "values_bitwise_equal": bool(
            torch.equal(production_output[1], candidate_output[1])
        ),
        "finite": bool(
            torch.isfinite(candidate_output[0]).all().item()
            and torch.isfinite(candidate_output[1]).all().item()
        ),
    }
    result["actual_direct_equivalence"]["passed"] = all(
        result["actual_direct_equivalence"].values()
    )
    del production_output, candidate_output
    emit(json.dumps({
        "static_alias": result["static_alias_audit"]["all_checks_pass"],
        "runtime_alias": result["runtime_alias_audit"]["passed"],
        "direct_equivalence": result["actual_direct_equivalence"],
    }, sort_keys=True))

    result["stage12"] = paired(
        {
            "production": lambda: ORIGINAL_GUARDED(actual),
            "candidate": lambda: CANDIDATE_GUARDED(actual),
        },
        12,
        "stage",
    )
    result["exclusivity_checks"]["after_stage"] = foreign_processes(
        str(props.uuid)
    )

    result["actual_plus_4_plus_16"] = []
    all_safe = True
    for rotation in (None, *STANDARD_ROTATIONS, *EXTRA_ROTATIONS):
        data, case_seed = matrix_for(rotation)
        production = audit(data, False)
        candidate = audit(data, True)
        parity = mask_parity(production, candidate)
        checker_equal = production["checker"] == candidate["checker"]
        finite_equal = production["finite"] == candidate["finite"]
        safe = bool(checker_equal and finite_equal and all(parity.values()))
        all_safe &= safe
        result["actual_plus_4_plus_16"].append(
            {
                "rotation": rotation,
                "declared_seed": case_seed,
                "production": production,
                "candidate": candidate,
                "mask_parity": parity,
                "checker_equal": checker_equal,
                "finite_equal": finite_equal,
                "safe": safe,
            }
        )
        emit(
            f"audit rotation={rotation} prod_strict={production['strict']} "
            f"cand_strict={candidate['strict']} checker_equal={checker_equal} "
            f"finite_equal={finite_equal} masks={all(parity.values())} "
            f"safe={safe}"
        )
        if rotation is not None:
            del data
    result["all_21_checker_mask_equivalent"] = all_safe
    result["exclusivity_checks"]["before_parent"] = foreign_processes(
        str(props.uuid)
    )
    result["parent20"] = paired(
        {
            "production": lambda: parent(actual, False),
            "candidate": lambda: parent(actual, True),
        },
        20,
        "parent",
    )
    parent_timing = result["parent20"]
    result["exclusivity_checks"]["finish"] = foreign_processes(str(props.uuid))
    exclusive_timing = all(
        not rows for rows in result["exclusivity_checks"].values()
    )
    result["gates"] = {
        "static_alias_audit": result["static_alias_audit"]["all_checks_pass"],
        "runtime_alias_audit": result["runtime_alias_audit"]["passed"],
        "actual_direct_bitwise_equivalence": result[
            "actual_direct_equivalence"
        ]["passed"],
        "actual_plus_4_plus_16_checker_mask_equivalence": all_safe,
        "timing_gpu_exclusive_at_all_checkpoints": exclusive_timing,
        "parent_saving_at_least_0_15_ms": (
            parent_timing["median_paired_saving_ms"] >= 0.15
        ),
        "parent_candidate_wins_at_least_15_of_20": (
            parent_timing["candidate_wins"] >= 15
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    result["production_identity_restored"] = bool(
        sub._lapack_even_guarded_fast is ORIGINAL_GUARDED
        and torch.linalg.eigh is ORIGINAL_EIGH
    )
    result["submission_sha256_after"] = source_hash()
    watchdog("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    emit(json.dumps({
        "decision": result["decision"],
        "gates": result["gates"],
        "stage_saving_ms": result["stage12"]["median_paired_saving_ms"],
        "parent_saving_ms": parent_timing["median_paired_saving_ms"],
        "parent_wins": parent_timing["candidate_wins"],
    }, sort_keys=True))
    write_log()


if __name__ == "__main__":
    main()
