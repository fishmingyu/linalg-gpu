"""E723: LAPACK-even rank96 Newton ownership audit.

Production applies an accurate Newton step to the selected rank96 repaired
subspace in ``lapack_even_manual`` and later applies an authoritative full512
Newton in ``_lapack_even_guarded_fast``.  This source-locked research harness
removes only the internal rank96 step.  If that screen fails, it can retain the
step at ``high`` matmul precision.  No production source is edited.
"""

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


EXPECTED_HASH = "d7a08ed8bd6ccf73496c8fbf61352eb0deec9790beab088ab71a9e80350dff63"
RESULT_PATH = ROOT / "results/e723_lapack_rank96_newton_ownership.json"
DECLARED_SEED = 780001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_MANUAL = sub.lapack_even_manual
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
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
        if (
            len(fields) >= 3
            and fields[1] == uuid
            and int(fields[0]) != os.getpid()
        ):
            rows.append(fields)
    return rows


def make_variants():
    source = inspect.getsource(ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e723_lapack_even_manual(", 1
    )
    block = '''    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(repair_rank, device=data.device).expand(batch, -1, -1)
    repaired = 0.5 * repaired @ (3.0 * eye - repaired.mT @ repaired)
    torch.set_float32_matmul_precision("high")
'''
    if source.count(block) != 1:
        raise RuntimeError("rank96 Newton ownership block changed")
    variants = {}
    for mode, replacement in (
        ("skip", ""),
        (
            "high",
            block.replace(
                'torch.set_float32_matmul_precision("highest")',
                'torch.set_float32_matmul_precision("high")',
                1,
            ),
        ),
    ):
        namespace = dict(sub.__dict__)
        exec(source.replace(block, replacement, 1), namespace)
        variants[mode] = namespace["e723_lapack_even_manual"]
    return variants


VARIANTS = make_variants()


@contextmanager
def patched_manual(mode: str):
    if mode == "production":
        manual = ORIGINAL_MANUAL
    else:
        manual = VARIANTS[mode]
    sub.lapack_even_manual = manual
    try:
        yield
    finally:
        sub.lapack_even_manual = ORIGINAL_MANUAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


def indices_from_keys(
    keys: list[tuple[float, float, float]],
    index_by_key: dict[tuple[float, float, float], int],
) -> list[int]:
    return sorted(index_by_key[key] for key in keys)


def checked(data: torch.Tensor, output) -> dict:
    checker = check_implementation(data, output)
    return {
        "checker": list(checker),
        "strict": bool(checker[0]),
        "finite": all(torch.isfinite(item).all().item() for item in output),
    }


@torch.no_grad()
def audit_case(data: torch.Tensor, mode: str) -> dict:
    keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(keys)}
    if len(index_by_key) != data.shape[0]:
        raise RuntimeError("row fingerprint collision")

    with patched_manual(mode):
        raw_q, raw_l, risk = sub._lapack_even_fast_solver(
            data,
            child_low_precision_sign=False,
            return_risk=True,
        )
    raw = checked(data, (raw_q, raw_l))
    raw.update(
        risk_finite=bool(torch.isfinite(risk).all().item()),
        risk_total_max=float(risk[:, 0].amax().item()),
        risk_remaining_max=float(risk[:, 1].amax().item()),
        risk_top16_indices=sorted(risk[:, 1].topk(16).indices.cpu().tolist()),
    )
    del raw_q, raw_l, risk

    guarded_hard_keys: list[tuple[float, float, float]] = []

    def guarded_safe(matrix: torch.Tensor):
        guarded_hard_keys.extend(row_keys(matrix))
        return ORIGINAL_SAFE(matrix)

    with patched_manual(mode):
        sub._lapack_even_safe_solver = guarded_safe
        try:
            guarded_output = sub._lapack_even_guarded_fast(data)
        finally:
            sub._lapack_even_safe_solver = ORIGINAL_SAFE
    guarded = checked(data, guarded_output)
    guarded["hard_fallback_indices"] = indices_from_keys(
        guarded_hard_keys, index_by_key
    )
    del guarded_output

    certified_hard_keys: list[tuple[float, float, float]] = []
    certificate_keys: list[tuple[float, float, float]] = []

    def certified_safe(matrix: torch.Tensor):
        certified_hard_keys.extend(row_keys(matrix))
        return ORIGINAL_SAFE(matrix)

    def audited_eigh(matrix: torch.Tensor, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (512, 512):
            certificate_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched_manual(mode):
        sub._lapack_even_safe_solver = certified_safe
        torch.linalg.eigh = audited_eigh
        try:
            certified_output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
            sub._lapack_even_safe_solver = ORIGINAL_SAFE
    certified = checked(data, certified_output)
    certified["hard_fallback_indices"] = indices_from_keys(
        certified_hard_keys, index_by_key
    )
    certified["outer_certificate_indices"] = indices_from_keys(
        certificate_keys, index_by_key
    )
    del certified_output
    return {"raw": raw, "guarded": guarded, "certified": certified}


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def paired(functions: dict[str, object], pairs: int, label: str) -> dict:
    for name in ("production", "candidate", "candidate", "production"):
        output = functions[name]()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    orders = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        orders.append(",".join(order))
        for name in order:
            local[name] = timed_once(functions[name])
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }
    return {
        "pairs": pairs,
        "orders": orders,
        "samples_ms": samples,
        "median_ms": medians,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
    }


def run_raw(data: torch.Tensor, mode: str):
    with patched_manual(mode):
        return sub._lapack_even_fast_solver(data, return_risk=True)


def run_parent(data: torch.Tensor, mode: str):
    with patched_manual(mode):
        return sub.custom_kernel(data)


def mask_parity(production: dict, candidate: dict) -> dict:
    return {
        "risk_top16_equal": (
            production["raw"]["risk_top16_indices"]
            == candidate["raw"]["risk_top16_indices"]
        ),
        "guarded_hard_fallback_equal": (
            production["guarded"]["hard_fallback_indices"]
            == candidate["guarded"]["hard_fallback_indices"]
        ),
        "certified_hard_fallback_equal": (
            production["certified"]["hard_fallback_indices"]
            == candidate["certified"]["hard_fallback_indices"]
        ),
        "outer_certificate_equal": (
            production["certified"]["outer_certificate_indices"]
            == candidate["certified"]["outer_certificate_indices"]
        ),
    }


def screen_passes(production: dict, candidate: dict) -> bool:
    parity = mask_parity(production, candidate)
    return (
        candidate["raw"]["finite"]
        and candidate["raw"]["risk_finite"]
        and candidate["raw"]["strict"] == production["raw"]["strict"]
        and candidate["guarded"]["strict"]
        and candidate["guarded"]["finite"]
        and candidate["certified"]["strict"]
        and candidate["certified"]["finite"]
        and all(parity.values())
    )


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "E723 LAPACK-even rank96 Newton ownership",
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
        "screen": {},
        "cases": [],
    }

    actual = matrix_for()
    production_actual = audit_case(actual, "production")
    result["screen"]["production"] = production_actual
    selected = None
    for mode in ("skip", "high"):
        candidate = audit_case(actual, mode)
        parity = mask_parity(production_actual, candidate)
        passed = screen_passes(production_actual, candidate)
        result["screen"][mode] = {
            "audit": candidate,
            "mask_parity": parity,
            "passed": passed,
        }
        print(
            f"screen mode={mode} raw={candidate['raw']['strict']}/"
            f"{candidate['raw']['finite']} guarded={candidate['guarded']['strict']}/"
            f"{candidate['guarded']['finite']} certified="
            f"{candidate['certified']['strict']}/{candidate['certified']['finite']} "
            f"masks={parity}",
            flush=True,
        )
        if passed:
            selected = mode
            break
    result["selected_mode"] = selected
    if selected is None:
        result["decision"] = "NO_GO_CORRECTNESS_SCREEN"
        result["submission_sha256_after"] = source_hash()
        assert_hash("finish_screen")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        return

    all_guarded_strict = True
    all_certified_strict = True
    all_finite = True
    all_masks_equal = True
    for rotation in (None, *ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else matrix_for(rotation)
        production = (
            production_actual if rotation is None else audit_case(data, "production")
        )
        candidate = (
            result["screen"][selected]["audit"]
            if rotation is None
            else audit_case(data, selected)
        )
        parity = mask_parity(production, candidate)
        row = {
            "label": label,
            "production": production,
            "candidate": candidate,
            "mask_parity": parity,
        }
        result["cases"].append(row)
        all_guarded_strict &= bool(candidate["guarded"]["strict"])
        all_certified_strict &= bool(candidate["certified"]["strict"])
        all_finite &= all(
            candidate[level]["finite"]
            for level in ("raw", "guarded", "certified")
        ) and candidate["raw"]["risk_finite"]
        all_masks_equal &= all(parity.values())
        print(
            f"{label} raw={candidate['raw']['strict']}/{candidate['raw']['finite']} "
            f"guarded={candidate['guarded']['strict']}/{candidate['guarded']['finite']} "
            f"certified={candidate['certified']['strict']}/"
            f"{candidate['certified']['finite']} masks={parity} "
            f"hard={candidate['guarded']['hard_fallback_indices']} "
            f"outer={candidate['certified']['outer_certificate_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["raw_stage24"] = paired(
        {
            "production": lambda: run_raw(actual, "production"),
            "candidate": lambda: run_raw(actual, selected),
        },
        24,
        "raw_stage",
    )
    result["parent32"] = paired(
        {
            "production": lambda: run_parent(actual, "production"),
            "candidate": lambda: run_parent(actual, selected),
        },
        32,
        "parent",
    )
    parent = result["parent32"]
    result["gates"] = {
        "guarded_actual_plus_4_strict": all_guarded_strict,
        "certified_actual_plus_4_strict": all_certified_strict,
        "raw_guarded_certified_finite": all_finite,
        "risk_hard_fallback_outer_certificate_masks_equal": all_masks_equal,
        "parent_saving_at_least_0_3_ms": (
            parent["median_paired_saving_ms"] >= 0.3
        ),
        "parent_candidate_wins_at_least_20_of_32": (
            parent["candidate_wins"] >= 20
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "selected_mode": selected,
                "gates": result["gates"],
                "raw_stage_saving_ms": result["raw_stage24"][
                    "median_paired_saving_ms"
                ],
                "raw_stage_wins": result["raw_stage24"]["candidate_wins"],
                "parent_saving_ms": parent["median_paired_saving_ms"],
                "parent_wins": parent["candidate_wins"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
