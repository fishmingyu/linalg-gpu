"""Research-only complete-QR ownership for nearrank positive768 root split.

Keep both low-side rank384 CQR checkpoints.  After the second checkpoint,
construct a complete Householder Q directly from the low range and delete all
high-side projector iteration, normalization, cross projection, and final CQR.
Two reuse variants exercise the existing n1024 CUDA compact-WY asset: a full
zero-padded replay and a cropped 768 replay over the same padded factors.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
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


EXPECTED_HASH = "abf45789e98c31ae52e17cdaeb516df02141adfb696eaede58cd35660bf98f4b"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770005
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_POSITIVE = sub.nearrank_positive768_candidate
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_FINISH = sub._asymmetric_split_finish


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    if str(props.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def padded_full_complete(low: torch.Tensor) -> torch.Tensor:
    padded = torch.zeros(
        (low.shape[0], 1024, 384), device=low.device, dtype=low.dtype
    )
    padded[:, :768, :] = low
    full = sub.compact_wy_orthogonalize_1024x384(
        None, padded, complete=True, newton_steps=0
    )
    return full[:, :768, :768].contiguous()


def identity768(batch: int, device) -> torch.Tensor:
    result = torch.empty((batch, 768, 768), device=device)
    total = result.numel()
    sub._e162_batched_identity512_kernel[(sub.triton.cdiv(total, 1024),)](
        result,
        total,
        N=768,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return result


@torch.no_grad()
def padded_factor_cropped_replay(low: torch.Tensor) -> torch.Tensor:
    """Reuse n1024 factor kernels but replay only the live 768 square."""
    batch = low.shape[0]
    h = torch.empty((batch, 1024, 1024), device=low.device)
    h[:, :, :384].zero_()
    h[:, :768, :384] = low
    tau = torch.empty((batch, 1024), device=low.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        first = sub._factor_pair(None, h, tau, 0, 0, 384)
        second = sub._factor_pair(None, h, tau, 2, 192, 384)
        result = identity768(batch, low.device)
        nodes = list(first[2] + second[2])
        first_replay = True
        for offset, reflector, triangular in reversed(nodes):
            live_reflector = reflector[:, : 768 - offset, :]
            if offset:
                active = result[:, offset:, offset:]
                projection = (
                    live_reflector.mT
                    if first_replay
                    else live_reflector.mT @ active
                )
            else:
                active = result
                projection = live_reflector.mT @ active
            active -= live_reflector @ (triangular.mT @ projection)
            first_replay = False
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


COMPLETERS = {
    "padded_full1024": padded_full_complete,
    "padded_factor_replay768": padded_factor_cropped_replay,
}


@torch.no_grad()
def complete_finish(
    mode,
    matrix,
    eye,
    low_projector,
    low,
    *,
    range_iterations,
    reorthogonalize_every,
    orthogonalize_fn,
    power_range_iteration,
    high_iterations,
    direct_complement,
    normalize_high,
    complete_qr=False,
):
    if (
        matrix.shape[-1] != 768
        or low.shape[-1] != 384
        or range_iterations != 10
        or reorthogonalize_every != 5
        or power_range_iteration
    ):
        return ORIGINAL_FINISH(
            matrix,
            eye,
            low_projector,
            low,
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=high_iterations,
            direct_complement=direct_complement,
            normalize_high=normalize_high,
            complete_qr=complete_qr,
        )
    # This is the exact low-side schedule from the symmetric production DAG.
    # Batch concatenation with high at checkpoint 5 does not couple matrices;
    # therefore retaining only the low CQR is mathematically identical there.
    for iteration in range(range_iterations):
        low = low_projector @ low
        if (iteration + 1) % reorthogonalize_every == 0:
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
        else:
            sub.normalize_columns_(low)
    basis = COMPLETERS[mode](low.contiguous())
    rank = low.shape[-1]
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children


@contextmanager
def finish_patched(mode: str):
    def wrapper(*args, **kwargs):
        return complete_finish(mode, *args, **kwargs)

    sub._asymmetric_split_finish = wrapper
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL_FINISH


@torch.no_grad()
def candidate_first_split(matrix: torch.Tensor, mode: str, **kwargs):
    kwargs = dict(kwargs)
    kwargs["asymmetric_high_iterations"] = 0
    kwargs["asymmetric_direct_complement"] = False
    kwargs["asymmetric_normalize_high"] = False
    with finish_patched(mode):
        return ORIGINAL_SPLIT(matrix, **kwargs)


def candidate_positive(mode: str, capture: dict | None = None):
    @torch.no_grad()
    def positive(matrix, *, split_fn=None, low_precision_sign=False):
        def dispatch(local_matrix, **kwargs):
            if local_matrix.shape[-1] == 768:
                if capture is not None and "matrix" not in capture:
                    capture["matrix"] = local_matrix.detach().clone()
                    capture["kwargs"] = dict(kwargs)
                return candidate_first_split(local_matrix, mode, **kwargs)
            return ORIGINAL_SPLIT(local_matrix, **kwargs)

        return ORIGINAL_POSITIVE(
            matrix,
            split_fn=dispatch,
            low_precision_sign=low_precision_sign,
        )

    return positive


@contextmanager
def parent_patched(mode: str, capture: dict | None = None):
    original = sub.nearrank_positive768_candidate
    sub.nearrank_positive768_candidate = candidate_positive(mode, capture)
    try:
        yield
    finally:
        sub.nearrank_positive768_candidate = original


@torch.no_grad()
def raw_parent(data: torch.Tensor, mode: str | None):
    if mode is None:
        return sub._nearrank1024_eigh(
            data, low_precision_projector=True, low_precision_sign=True
        )
    with parent_patched(mode):
        return sub._nearrank1024_eigh(
            data, low_precision_projector=True, low_precision_sign=True
        )


@torch.no_grad()
def guarded_parent(data: torch.Tensor, mode: str | None):
    if mode is None:
        return sub.custom_kernel(data)
    with parent_patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def counted_guarded(data: torch.Tensor, mode: str | None) -> dict:
    original_eigh = torch.linalg.eigh
    fallback = {"full_n1024_calls": 0, "full_n1024_rows": 0}

    def counted(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-2:] == (1024, 1024):
            fallback["full_n1024_calls"] += 1
            fallback["full_n1024_rows"] += int(matrix.shape[0])
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        output = guarded_parent(data, mode)
    finally:
        torch.linalg.eigh = original_eigh
    checker = check_implementation(data, output)
    del output
    return {"checker": checker, "fallback": fallback}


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


def paired(functions: dict, pairs: int) -> dict:
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = tuple(functions) if pair % 2 == 0 else tuple(reversed(functions))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def basis_health(basis: torch.Tensor) -> dict:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = basis.mT @ basis
    finally:
        torch.set_float32_matmul_precision(previous)
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    return {
        "finite": bool(torch.isfinite(basis).all().item()),
        "orthogonality_amax": float(gram.abs().amax().item()),
        "orthogonality_l1_max": float(gram.abs().sum(dim=-1).amax().item()),
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "nearrank positive768 low-owned complete QR",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "dag": {
            "production": "iterate low+high for 10, joined CQR at 5, low CQR at 10, cross project high, final high CQR",
            "candidate": "iterate low only for 10, low CQR at 5 and 10, complete QR(low), no high-side range DAG",
        },
        "variants": {},
    }
    actual = matrix_for()
    production_raw_output = raw_parent(actual, None)
    production_raw_checker = check_implementation(actual, production_raw_output)
    del production_raw_output
    production_guard = counted_guarded(actual, None)

    # Dedicated capture call: candidate dispatch sees the exact positive768
    # matrix and parameter pack.  Capture/tracing is absent from all timings.
    capture = {}
    with parent_patched("padded_factor_replay768", capture):
        captured_output = sub.custom_kernel(actual)
    capture_checker = check_implementation(actual, captured_output)
    del captured_output
    if set(capture) != {"matrix", "kwargs"}:
        raise RuntimeError(f"positive768 capture failed: {capture.keys()}")
    split_matrix = capture["matrix"]
    split_kwargs = capture["kwargs"]
    result["capture"] = {
        "shape": list(split_matrix.shape),
        "checker": capture_checker,
        "kwargs": split_kwargs,
    }

    survivors = []
    for mode in COMPLETERS:
        raw_output = raw_parent(actual, mode)
        raw_checker = check_implementation(actual, raw_output)
        del raw_output
        guarded = counted_guarded(actual, mode)
        stage24 = paired(
            {
                "production": lambda: ORIGINAL_SPLIT(split_matrix, **split_kwargs),
                "candidate": lambda mode=mode: candidate_first_split(
                    split_matrix, mode, **split_kwargs
                ),
            },
            24,
        )
        candidate_basis, _ = candidate_first_split(
            split_matrix, mode, **split_kwargs
        )
        stage24["candidate_basis_health"] = basis_health(candidate_basis)
        del candidate_basis
        row = {
            "actual_raw_checker": raw_checker,
            "actual_guarded": guarded,
            "stage24": stage24,
            "rotations": [],
            "parent32": None,
            "gate": False,
        }
        result["variants"][mode] = row
        print(
            f"{mode} raw={raw_checker[0]} guarded={guarded['checker'][0]} "
            f"fallback={guarded['fallback']} stage_save="
            f"{stage24['median_paired_saving_ms']:.6f}ms "
            f"wins={stage24['wins']}/24",
            flush=True,
        )
        if (
            guarded["checker"][0]
            and (raw_checker[0] or not production_raw_checker[0])
            and guarded["fallback"] == production_guard["fallback"]
            and stage24["wins"] >= 18
        ):
            survivors.append(mode)

    production_rotation_guards = {}
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        production_raw_output = raw_parent(data, None)
        production_raw_check = check_implementation(data, production_raw_output)
        del production_raw_output
        production_rotation_guards[str(rotation)] = counted_guarded(data, None)
        production_rotation_guards[str(rotation)]["raw_checker"] = production_raw_check
        for mode in survivors:
            raw_output = raw_parent(data, mode)
            raw_checker = check_implementation(data, raw_output)
            del raw_output
            guarded = counted_guarded(data, mode)
            result["variants"][mode]["rotations"].append(
                {
                    "global_seed": rotation,
                    "raw_checker": raw_checker,
                    "guarded": guarded,
                    "production_fallback": production_rotation_guards[str(rotation)]["fallback"],
                }
            )
            print(
                f"{mode} rotation={rotation} raw={raw_checker[0]} "
                f"guarded={guarded['checker'][0]} fallback={guarded['fallback']}",
                flush=True,
            )
        del data

    for mode in survivors:
        row = result["variants"][mode]
        rotations_ok = bool(
            len(row["rotations"]) == len(ROTATIONS)
            and all(item["guarded"]["checker"][0] for item in row["rotations"])
            and all(
                item["raw_checker"][0]
                or not production_rotation_guards[str(item["global_seed"])]["raw_checker"][0]
                for item in row["rotations"]
            )
            and all(
                item["guarded"]["fallback"] == item["production_fallback"]
                for item in row["rotations"]
            )
        )
        if not rotations_ok:
            continue
        row["parent32"] = paired(
            {
                "production": lambda: guarded_parent(actual, None),
                "candidate": lambda mode=mode: guarded_parent(actual, mode),
            },
            32,
        )
        row["gate"] = bool(
            row["parent32"]["median_paired_saving_ms"] >= 0.8
            and row["parent32"]["wins"] >= 24
        )
        print(
            f"{mode} parent_save={row['parent32']['median_paired_saving_ms']:.6f}ms "
            f"wins={row['parent32']['wins']}/32 gate={row['gate']}",
            flush=True,
        )

    result["production_actual_raw_checker"] = production_raw_checker
    result["production_actual_guarded"] = production_guard
    result["production_rotation_guards"] = production_rotation_guards
    promoted = [
        mode for mode, row in result["variants"].items() if row["gate"]
    ]
    result["promoted"] = promoted
    best_stage = max(
        (
            row["stage24"]["median_paired_saving_ms"]
            for row in result["variants"].values()
        ),
        default=float("-inf"),
    )
    result["native_cuda_recommendation"] = (
        "PARAMETERIZE_EXISTING_ASSET"
        if promoted
        else (
            "WRITE_NATIVE_768_ONLY_IF_ESTIMATED_PADDING_TAX_EXCEEDS_PARENT_DEFICIT"
            if best_stage > 0.8
            else "NO_DEDICATED_CUDA"
        )
    )
    result["decision"] = "GO" if promoted else "NO_GO"
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    output = ROOT / "results/e672_nearrank_positive768_complete_qr.json"
    output.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "promoted": promoted,
        "native_cuda_recommendation": result["native_cuda_recommendation"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
