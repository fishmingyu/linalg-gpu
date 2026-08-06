"""E772: audit mixed512 post-solve ownership and batch the common Newton wave.

Research only.  The production source is hash locked and never edited.  The
candidate defers exactly two route-local full-n512 Newton corrections:

* lowrank86, after the positive384 solve and before its certificate;
* pooled dense248 + PSD83, after the zero-tail merge and before the PSD guard.

The raw vectors are packed into one batch417 Newton wave, then split back.
All route-specific Rayleigh, sort/gather, certificate, and fallback ownership
is retained.  Timing and execution use only the default CUDA stream.
"""

from __future__ import annotations

import contextlib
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


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 24
GATE_MS = 0.50
OUTPUT = ROOT / "results/e772_mixed512_common_newton.json"
REPORT = ROOT / "results/e772_mixed512_common_newton.md"
LOG = ROOT / "results/e772_mixed512_common_newton.log"

ORIGINAL_LOW = sub._e212_mixed_lowrank512
ORIGINAL_DENSE = sub.mixed_dense_fast
ORIGINAL_SCHEDULER = sub._mixed512_eigh_scheduled
ORIGINAL_CERTIFICATE = sub._certify_eigh_output

LOWRANK_WINDOWS = (
    (1, 4, -8, 8),
    (7, 16, -4, 4),
    (5, 8, -8, 8),
    (13, 16, -4, 4),
    (1, 1, -40, 0),
)

_CERTIFICATE_REPAIRS: list[torch.Tensor] = []
_PSD_REPAIRS: list[torch.Tensor] = []
_CAPTURE = False


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(
            f"wrong physical GPU: expected {EXPECTED_GPU_UUID}, got {uuid}"
        )
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(
                {"pid": int(fields[0]), "used_memory_mib": fields[2]}
            )
    if foreign:
        raise RuntimeError(f"foreign processes at {stage}: {foreign}")
    return {
        "stage": stage,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


def matrix_for(rotation: int | None = None):
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return (
        generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        ),
        declared,
    )


@torch.no_grad()
def packed_routes(data: torch.Tensor):
    _, stats = sub._e154_fused_n512_route(data)
    batch = data.shape[0]
    route_ids = torch.empty(
        (batch,), device=data.device, dtype=torch.int32
    )
    counts_device = torch.zeros(
        (9,), device=data.device, dtype=torch.int32
    )
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=sub.triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i] : starts[i + 1]] for i in range(9)]
    global_indices = [
        [int(x) for x in order[starts[i] : starts[i + 1]].cpu().tolist()]
        for i in range(9)
    ]
    return groups, counts, global_indices


def _e772_deferred_lowrank_output(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    *args,
    **kwargs,
):
    del data, args, kwargs
    return vectors, values


def build_raw_lowrank():
    source = inspect.getsource(ORIGINAL_LOW).replace(
        "def _e212_mixed_lowrank512(",
        "def _e772_mixed_lowrank512_raw(",
        1,
    )
    newton = '''        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
'''
    if source.count(newton) != 1:
        raise RuntimeError("lowrank final Newton anchor changed")
    source = source.replace(newton, "", 1)
    if source.count("        return _certify_eigh_output(\n") != 1:
        raise RuntimeError("lowrank certificate anchor changed")
    source = source.replace(
        "        return _certify_eigh_output(\n",
        "        return _e772_deferred_lowrank_output(\n",
        1,
    )
    sub._e772_deferred_lowrank_output = _e772_deferred_lowrank_output
    exec(compile(source, __file__, "exec"), sub.__dict__)
    return sub._e772_mixed_lowrank512_raw, source


RAW_LOWRANK, RAW_LOWRANK_SOURCE = build_raw_lowrank()


@torch.no_grad()
def raw_dense(data: torch.Tensor, *, hybrid_solver=None):
    del hybrid_solver
    return sub.truncated_range_eigh(
        data,
        power_steps=1,
        projected_solver="owned320",
        tail_values="zero",
        final_newton=False,
        newton_precision="high",
        range_orthogonalization="normalize",
    )


@torch.no_grad()
def common_newton(
    lowrank_vectors: torch.Tensor,
    unified_vectors: torch.Tensor,
):
    lowrank_count = lowrank_vectors.shape[0]
    vectors = torch.cat((lowrank_vectors, unified_vectors), dim=0)
    if vectors.shape[0]:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        try:
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
        finally:
            torch.set_float32_matmul_precision(previous)
    return vectors[:lowrank_count], vectors[lowrank_count:]


@torch.no_grad()
def certify_lowrank(data: torch.Tensor, output):
    if not data.shape[0]:
        return output
    return sub._certify_eigh_output(
        data,
        output[0],
        output[1],
        windows=LOWRANK_WINDOWS,
        eigen_margin=0.90,
    )


def record_psd_risk(risk: torch.Tensor) -> None:
    if _CAPTURE:
        _PSD_REPAIRS.append(risk.detach().clone())


def build_scheduler(*, candidate: bool, capture: bool):
    label = (
        "candidate_capture" if candidate and capture else
        "candidate" if candidate else
        "production_capture" if capture else "production"
    )
    source = inspect.getsource(ORIGINAL_SCHEDULER).replace(
        "def _mixed512_eigh_scheduled(\n",
        f"def _e772_{label}_scheduler(\n",
        1,
    )
    if candidate:
        low_call = "        lowrank_output = _e212_mixed_lowrank512(lowrank_input)\n"
        raw_low_call = "        lowrank_output = _e772_mixed_lowrank512_raw(lowrank_input)\n"
        if source.count(low_call) != 1:
            raise RuntimeError("scheduler lowrank call anchor changed")
        source = source.replace(low_call, raw_low_call, 1)
        original_block = '''    unified_input = torch.cat((dense_input, psd_input), dim=0)
    if unified_input.shape[0]:
        unified_vectors, unified_values = mixed_dense_fast(
            unified_input, hybrid_solver=hybrid_eigh_512
        )
        dense_count = dense_input.shape[0]
        dense_output = (
            unified_vectors[:dense_count],
            unified_values[:dense_count],
        )
        psd_output = (
            unified_vectors[dense_count:],
            unified_values[dense_count:],
        )
    else:
        empty_values = data.new_empty((0, n))
        dense_output = (
            dense_input,
            empty_values,
        )
        psd_output = (psd_input, empty_values)
'''
        candidate_block = '''    unified_input = torch.cat((dense_input, psd_input), dim=0)
    if unified_input.shape[0]:
        unified_vectors, unified_values = _e772_raw_dense(
            unified_input, hybrid_solver=hybrid_eigh_512
        )
    else:
        unified_vectors = unified_input
        unified_values = data.new_empty((0, n))
    lowrank_vectors, unified_vectors = _e772_common_newton(
        lowrank_output[0], unified_vectors
    )
    lowrank_output = _e772_certify_lowrank(
        lowrank_input, (lowrank_vectors, lowrank_output[1])
    )
    dense_count = dense_input.shape[0]
    dense_output = (
        unified_vectors[:dense_count],
        unified_values[:dense_count],
    )
    psd_output = (
        unified_vectors[dense_count:],
        unified_values[dense_count:],
    )
'''
        if source.count(original_block) != 1:
            raise RuntimeError("scheduler unified solver block anchor changed")
        source = source.replace(original_block, candidate_block, 1)
    if capture:
        anchor = "        psd_risk = psd_gram.abs().sum(dim=1).amax(dim=1) > 5.0e-3\n"
        replacement = anchor + "        _e772_record_psd_risk(psd_risk)\n"
        if source.count(anchor) != 1:
            raise RuntimeError("scheduler PSD risk anchor changed")
        source = source.replace(anchor, replacement, 1)
    sub._e772_raw_dense = raw_dense
    sub._e772_common_newton = common_newton
    sub._e772_certify_lowrank = certify_lowrank
    sub._e772_record_psd_risk = record_psd_risk
    exec(compile(source, __file__, "exec"), sub.__dict__)
    return getattr(sub, f"_e772_{label}_scheduler"), source


CANDIDATE_SCHEDULER, CANDIDATE_SOURCE = build_scheduler(
    candidate=True, capture=False
)
PRODUCTION_CAPTURE_SCHEDULER, _ = build_scheduler(
    candidate=False, capture=True
)
CANDIDATE_CAPTURE_SCHEDULER, _ = build_scheduler(
    candidate=True, capture=True
)


@torch.no_grad()
def lowrank_repair_mask(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows,
    eigen_margin: float,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        chunks = []
        n = data.shape[-1]
        for numerator, denominator, left, right in windows:
            center = numerator * n // denominator
            chunks.append(
                torch.arange(
                    max(0, center + left),
                    min(n, center + right),
                    device=data.device,
                )
            )
        indices = torch.cat(chunks)
        selected = vectors.index_select(2, indices)
        selected_values = values.index_select(1, indices)
        residual = data @ selected - selected * selected_values[:, None, :]
        matrix_scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        eigen_score = residual.abs().sum(dim=1).amax(dim=1) / matrix_scale
        selected_count = selected.shape[-1]
        orthogonality_score = (
            selected.mT @ selected
            - torch.eye(selected_count, device=data.device)
        ).abs().sum(dim=1).amax(dim=1)
        value_scale = values.abs().amax(dim=1).clamp_min(1.0)
        ordering_score = (
            values[:, :-1] - values[:, 1:]
        ).amax(dim=1) / value_scale
        eps = torch.finfo(torch.float32).eps
        safe = (
            (eigen_score <= eigen_margin * 200.0 * n * eps)
            & (orthogonality_score <= 0.002)
            & (ordering_score <= 0.975 * 100.0 * n * eps)
            & torch.isfinite(eigen_score)
            & torch.isfinite(orthogonality_score)
            & torch.isfinite(ordering_score)
        )
        return ~safe
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def capture_certificate(
    data: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    windows=(),
    *,
    adaptive_gap_count: int = 0,
    eigen_margin: float = 0.975,
    residual_probe_count: int = 0,
    residual_probe_threshold: float = 0.0,
    matrix_scale: torch.Tensor | None = None,
):
    if windows == LOWRANK_WINDOWS and data.shape[-1] == 512:
        repair = lowrank_repair_mask(
            data, vectors, values, windows, eigen_margin
        )
        _CERTIFICATE_REPAIRS.append(repair.detach().clone())
    return ORIGINAL_CERTIFICATE(
        data,
        vectors,
        values,
        windows,
        adaptive_gap_count=adaptive_gap_count,
        eigen_margin=eigen_margin,
        residual_probe_count=residual_probe_count,
        residual_probe_threshold=residual_probe_threshold,
        matrix_scale=matrix_scale,
    )


@contextlib.contextmanager
def scheduler_mode(candidate: bool, *, capture: bool = False):
    global _CAPTURE
    previous_capture = _CAPTURE
    _CAPTURE = capture
    if capture:
        _CERTIFICATE_REPAIRS.clear()
        _PSD_REPAIRS.clear()
        scheduler = (
            CANDIDATE_CAPTURE_SCHEDULER
            if candidate
            else PRODUCTION_CAPTURE_SCHEDULER
        )
        sub._certify_eigh_output = capture_certificate
    else:
        scheduler = CANDIDATE_SCHEDULER if candidate else ORIGINAL_SCHEDULER
    sub._mixed512_eigh_scheduled = scheduler
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL_SCHEDULER
        sub._certify_eigh_output = ORIGINAL_CERTIFICATE
        _CAPTURE = previous_capture


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with scheduler_mode(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def captured_parent(data: torch.Tensor, candidate: bool):
    with scheduler_mode(candidate, capture=True):
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        certificate = [mask.clone() for mask in _CERTIFICATE_REPAIRS]
        psd = [mask.clone() for mask in _PSD_REPAIRS]
    if len(certificate) != 1:
        raise RuntimeError(
            f"expected one lowrank certificate mask, got {len(certificate)}"
        )
    if len(psd) != 1:
        raise RuntimeError(f"expected one PSD guard mask, got {len(psd)}")
    return output, certificate[0], psd[0]


@torch.no_grad()
def apply_psd_guard(
    psd_input: torch.Tensor,
    rowscale_input: torch.Tensor,
    dense_count: int,
    unified_output,
):
    vectors, values = unified_output
    if not psd_input.shape[0]:
        return (vectors, values), torch.zeros(
            0, device=vectors.device, dtype=torch.bool
        )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        psd_vectors = vectors[dense_count:]
        gram = psd_vectors.mT @ psd_vectors
        gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        risk = gram.abs().sum(dim=1).amax(dim=1) > 5.0e-3
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(risk.any().item()):
        safe_psd, _ = sub.mixed_psd_rowscale_fused(
            psd_input[risk].contiguous(),
            rowscale_input[:0].contiguous(),
            qr_module=None,
        )
        vectors = vectors.clone()
        values = values.clone()
        psd_indices = torch.nonzero(risk, as_tuple=False).flatten() + dense_count
        vectors[psd_indices] = safe_psd[0]
        values[psd_indices] = safe_psd[1]
    return (vectors, values), risk


@torch.no_grad()
def stage(
    lowrank_input: torch.Tensor,
    dense_input: torch.Tensor,
    psd_input: torch.Tensor,
    rowscale_input: torch.Tensor,
    candidate: bool,
):
    unified_input = torch.cat((dense_input, psd_input), dim=0)
    if candidate:
        lowrank_output = RAW_LOWRANK(lowrank_input)
        unified_output = raw_dense(unified_input)
        lowrank_vectors, unified_vectors = common_newton(
            lowrank_output[0], unified_output[0]
        )
        lowrank_output = certify_lowrank(
            lowrank_input, (lowrank_vectors, lowrank_output[1])
        )
        unified_output = (unified_vectors, unified_output[1])
    else:
        lowrank_output = ORIGINAL_LOW(lowrank_input)
        unified_output = ORIGINAL_DENSE(
            unified_input, hybrid_solver=sub.hybrid_eigh_512
        )
    unified_output, risk = apply_psd_guard(
        psd_input,
        rowscale_input,
        dense_input.shape[0],
        unified_output,
    )
    return lowrank_output, unified_output, risk


def checker(data: torch.Tensor, output) -> dict:
    checked = check_implementation(data, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(checked[0]), str(checked[1])],
        "finite": finite,
        "passed": bool(checked[0] and finite),
    }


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
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{pair_index + 1}")
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


def mask_record(
    repair: torch.Tensor,
    global_indices: list[int],
) -> dict:
    local = [
        int(x) for x in torch.nonzero(repair, as_tuple=False)[:, 0].cpu().tolist()
    ]
    return {
        "count": len(local),
        "local_indices": local,
        "global_indices": [global_indices[index] for index in local],
    }


def ownership_ledger(counts: list[int]) -> dict:
    return {
        "route_order": [
            "lowrank", "unknown", "spectrum", "band", "dense",
            "repeated", "clustered", "psd", "rowscale",
        ],
        "actual_counts": counts,
        "lowrank86": {
            "count": counts[0],
            "raw_solver": "null128 + positive384 hierarchical eigensolve",
            "full512_newton": "one high-precision pass; deferred by E772",
            "rayleigh": "positive384 owns full Rayleigh plus local16 RR",
            "sort_gather": "positive384 sorts; null zeros are a fixed prefix",
            "final_guard": "selected88 residual/orthogonality/order certificate",
            "ownership": "positive384 Newton/Rayleigh/RR remain numerical; only the outer full512 Newton is common",
        },
        "dense_plus_psd331": {
            "count": counts[4] + counts[7],
            "dense_count": counts[4],
            "psd_count": counts[7],
            "raw_solver": "pooled rank320 range + owned320 + complete-QR tail192",
            "full512_newton": "one high-precision pass; deferred by E772",
            "rayleigh": "none at full512",
            "sort_gather": "_e159_dense512_merge inserts zero tail between negative and positive sorted top values",
            "final_guard": "PSD suffix exact full Gram; risky rows use PSD specialist",
            "ownership": "zero-tail merge ordering and PSD guard remain numerical; only the outer full512 Newton is common",
        },
        "repeated43": {
            "count": counts[5],
            "full512_newton": "initial eigenspace whitening plus a second correction after route-local Sylvester rotation",
            "rayleigh": "projected matrix only; eigenvalues are analytic repeated nodes",
            "sort_gather": "none; analytic group order",
            "ownership": "post-Sylvester Newton cannot move before the route-local rotation; sharing it would delay the common wave until this serial route finishes",
        },
        "clustered35": {
            "count": counts[6],
            "full512_newton": "none",
            "rayleigh": "none; eigenvalues are analytic -1/+1",
            "sort_gather": "none; analytic order",
            "ownership": "only boundary residual guard and exact risky-row fallback; no duplicate pass to absorb",
        },
        "spectrum52": {
            "count": counts[2],
            "full512_newton": "highest-precision pass after two n256 leaves",
            "rayleigh": "mandatory full512 immediately after Newton",
            "sort_gather": "mandatory because leaf concatenation is not globally ordered",
            "ownership": "Newton feeds route-local Rayleigh values and sort/gather, so extracting only Newton adds packing and a dependency split",
        },
        "rowscale42": {
            "count": counts[8],
            "full512_newton": "none",
            "rayleigh": "none; n256 leaf values plus exact zero suffix",
            "sort_gather": "mandatory to interleave signed leaf values with 256 zeros",
            "ownership": "input-mass guard and exact fallback own safety; no duplicate full512 correction",
        },
        "band51_unknown0": {
            "count": counts[1] + counts[3],
            "ownership": "owned exact solver; band residual guard repairs rare schedule races; outside common approximate correction",
        },
    }


def render_report(result: dict) -> str:
    counts = result["route_counts"]
    stage = result["stage24"]
    parent_row = result["parent24"]
    lines = [
        "# E772 mixed512 common-DAG ownership audit",
        "",
        f"Production SHA256: `{EXPECTED_HASH}` (unchanged). Default stream only.",
        "",
        "## Actual route ledger",
        "",
        "| Route | Count | Final full512 ownership | Share decision |",
        "|---|---:|---|---|",
        f"| lowrank | {counts[0]} | outer high Newton; positive384 Rayleigh/RR + selected certificate | defer Newton into common wave |",
        f"| spectrum | {counts[2]} | highest Newton -> Rayleigh -> sort/gather | retain together |",
        f"| band | {counts[3]} | exact solve + residual race guard | no approximate pass |",
        f"| dense | {counts[4]} | pooled high Newton; zero-tail ordered merge | defer Newton into common wave |",
        f"| repeated | {counts[5]} | Newton after route-local Sylvester | retain after rotation |",
        f"| clustered | {counts[6]} | analytic values + boundary guard | no full pass to share |",
        f"| PSD | {counts[7]} | pooled high Newton + exact Gram guard | defer Newton; retain guard |",
        f"| rowscale | {counts[8]} | n256 leaf + zero interleave sort + input guard | no full pass to share |",
        "",
        "## Candidate",
        "",
        "The candidate emits raw lowrank Q/L and raw pooled dense/PSD Q/L, packs "
        f"{counts[0] + counts[4] + counts[7]} vectors, runs one common high-precision "
        "full512 Newton wave, then executes the original lowrank certificate and PSD guard.",
        "",
        f"Stage paired median: production {stage['production_median_ms']:.6f} ms, "
        f"candidate {stage['candidate_median_ms']:.6f} ms, saving "
        f"{stage['paired_saving_median_ms']:+.6f} ms.",
        "",
        f"Parent paired median: production {parent_row['production_median_ms']:.6f} ms, "
        f"candidate {parent_row['candidate_median_ms']:.6f} ms, saving "
        f"{parent_row['paired_saving_median_ms']:+.6f} ms.",
        "",
        f"Decision: **{result['decision']}**; the required stage and parent gate is "
        f"at least {GATE_MS:.2f} ms each.",
        "",
        "Whole-parent strict checker and lowrank/PSD repair-mask details are in the JSON artifact.",
        "",
    ]
    return "\n".join(lines)


@torch.no_grad()
def main() -> None:
    watchdog("start")
    before = environment("start")
    lines = [f"start_hash={source_hash()}"]
    actual, declared = matrix_for()
    groups, counts, global_indices = packed_routes(actual)
    (
        lowrank,
        unknown,
        spectrum,
        band,
        dense,
        repeated,
        clustered,
        psd,
        rowscale,
    ) = groups
    del unknown, spectrum, band, repeated, clustered
    if counts != [86, 0, 52, 51, 248, 43, 35, 83, 42]:
        raise RuntimeError(f"unexpected actual route counts: {counts}")

    production_output, production_low_mask, production_psd_mask = (
        captured_parent(actual, False)
    )
    candidate_output, candidate_low_mask, candidate_psd_mask = (
        captured_parent(actual, True)
    )
    production_check = checker(actual, production_output)
    candidate_check = checker(actual, candidate_output)
    mask_parity = {
        "lowrank_equal": bool(
            torch.equal(production_low_mask, candidate_low_mask)
        ),
        "psd_equal": bool(torch.equal(production_psd_mask, candidate_psd_mask)),
        "production_lowrank": mask_record(
            production_low_mask, global_indices[0]
        ),
        "candidate_lowrank": mask_record(
            candidate_low_mask, global_indices[0]
        ),
        "production_psd": mask_record(
            production_psd_mask, global_indices[7]
        ),
        "candidate_psd": mask_record(
            candidate_psd_mask, global_indices[7]
        ),
    }
    actual_screen_pass = bool(
        production_check["passed"]
        and candidate_check["passed"]
        and mask_parity["lowrank_equal"]
        and mask_parity["psd_equal"]
    )
    print(
        f"actual checker={candidate_check['passed']} "
        f"lowrank_mask_equal={mask_parity['lowrank_equal']} "
        f"psd_mask_equal={mask_parity['psd_equal']}",
        flush=True,
    )

    rotation_screens = []
    for rotation in ROTATIONS:
        matrix, rotation_declared = matrix_for(rotation)
        output, low_mask, psd_mask = captured_parent(matrix, True)
        checked = checker(matrix, output)
        _, rotation_counts, _ = packed_routes(matrix)
        row = {
            "rotation": rotation,
            "declared_seed": rotation_declared,
            "route_counts": rotation_counts,
            "checker": checked,
            "lowrank_repair_count": int(low_mask.sum().item()),
            "psd_repair_count": int(psd_mask.sum().item()),
        }
        rotation_screens.append(row)
        print(
            f"rotation={rotation} checker={checked['passed']} "
            f"lowrank_repair={row['lowrank_repair_count']} "
            f"psd_repair={row['psd_repair_count']}",
            flush=True,
        )
        del output, matrix
        watchdog(f"rotation_{rotation}")
    screens_pass = actual_screen_pass and all(
        row["checker"]["passed"] for row in rotation_screens
    )

    stage_production = lambda: stage(lowrank, dense, psd, rowscale, False)
    stage_candidate = lambda: stage(lowrank, dense, psd, rowscale, True)
    stage_timing = paired(
        stage_production,
        stage_candidate,
        STAGE_PAIRS,
        "stage",
        lines,
    )
    parent_timing = paired(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        PARENT_PAIRS,
        "parent",
        lines,
    )

    gate = bool(
        screens_pass
        and stage_timing["paired_saving_median_ms"] >= GATE_MS
        and parent_timing["paired_saving_median_ms"] >= GATE_MS
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_CORRECTNESS" if not screens_pass else "NO_GO_GATE"
    )
    watchdog("finish")
    after = environment("finish")
    result = {
        "experiment": "E772 mixed512 common final-Newton DAG",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "declared_seed": declared,
        "environment_before": before,
        "environment_after": after,
        "route_counts": counts,
        "route_global_indices": {
            name: indices
            for name, indices in zip(
                (
                    "lowrank", "unknown", "spectrum", "band", "dense",
                    "repeated", "clustered", "psd", "rowscale",
                ),
                global_indices,
            )
        },
        "static_call_graph": {
            "scheduler": "submission.py:10125 _mixed512_eigh_scheduled",
            "lowrank": "submission.py:10058 _e212_mixed_lowrank512 -> :9988 _e212_mixed_positive384_eigh -> _certify_eigh_output",
            "dense_psd": "submission.py:21864 mixed_dense_fast -> :21730 truncated_range_eigh -> :23696 _e159_dense512_merge",
            "spectrum": "submission.py:9814 _e484_mixed_spectrum_post",
            "repeated": "submission.py:7252 mixed_repeated_krylov_eigh",
            "clustered": "submission.py:10393 _clustered512_eigh_qr",
            "rowscale": "scheduler inline sort/gather -> submission.py:9711 _mixed512_rowscale_input_guard",
        },
        "ownership_ledger": ownership_ledger(counts),
        "candidate": {
            "raw_groups": ["lowrank86", "dense248+PSD83"],
            "common_batch": counts[0] + counts[4] + counts[7],
            "deleted_route_local_passes": [
                "lowrank outer full512 high Newton",
                "dense+PSD pooled outer full512 high Newton",
            ],
            "inserted_common_pass": "one batch417 full512 high Newton",
            "retained": [
                "lowrank positive384 Rayleigh/local16 RR/sort",
                "lowrank selected88 final certificate and exact fallback",
                "dense+PSD zero-tail ordered merge",
                "PSD exact final Gram guard and specialist fallback",
            ],
        },
        "actual": {
            "production_checker": production_check,
            "candidate_checker": candidate_check,
            "repair_mask_parity": mask_parity,
            "passed": actual_screen_pass,
        },
        "rotation_screens": rotation_screens,
        "screens_pass": screens_pass,
        "stage24": stage_timing,
        "parent24": parent_timing,
        "gate": {
            "required_stage_saving_ms": GATE_MS,
            "required_parent_saving_ms": GATE_MS,
            "passed": gate,
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.write_text(render_report(result))
    lines.append(
        f"decision={decision} stage_saving="
        f"{stage_timing['paired_saving_median_ms']:+.6f} "
        f"parent_saving={parent_timing['paired_saving_median_ms']:+.6f}"
    )
    LOG.write_text("\n".join(lines) + "\n")
    print(
        "FINAL_RESULT",
        json.dumps(
            {
                "decision": decision,
                "actual": result["actual"],
                "stage": stage_timing,
                "parent": parent_timing,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
