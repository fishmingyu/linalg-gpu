"""BW463: fuse sign-to-projector pointwise producers in both n512 roots.

The dependent matrix-sign GEMMs are already efficient library calls.  The
next common boundary is pointwise: rankdef casts its FP16 sign to FP32 before
forming 0.5*(I-S), while LAPACK materializes S-shift*I before forming the same
projector.  Two Triton kernels preserve those operation orders but eliminate
the intermediate and synthesize identity entries from row==column.
"""

from __future__ import annotations

import argparse
import contextlib
import inspect
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
RANKDEF_SPEC = ("rankdef512", 640, 512, 0, 770003, "rankdef")
LAPACK_SPEC = (
    "lapack512", 640, 512, 0, 780001, "lapack_dense_even_spectrum"
)
CASES = (RANKDEF_SPEC, LAPACK_SPEC)
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
ORIGINAL_RANK_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_LAP_ROOT = sub.reuse_zero_root_split


@triton.jit
def _half_sign_projector_kernel(sign, output, total, n: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    element = offsets % (n * n)
    row = element // n
    column = element - row * n
    value = tl.load(sign + offsets, mask=mask, other=0.0).to(tl.float32)
    identity = (row == column).to(tl.float32)
    tl.store(output + offsets, 0.5 * (identity - value), mask=mask)


@triton.jit
def _shifted_sign_projector_kernel(
    sign, shift, output, total, n: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (n * n)
    element = offsets - matrix * n * n
    row = element // n
    column = element - row * n
    identity = (row == column).to(tl.float32)
    sign_value = tl.load(sign + offsets, mask=mask, other=0.0)
    shift_value = tl.load(shift + matrix, mask=mask, other=0.0)
    shifted = sign_value - shift_value * identity
    tl.store(output + offsets, 0.5 * (identity - shifted), mask=mask)


@torch.no_grad()
def half_projector(sign: torch.Tensor) -> torch.Tensor:
    output = torch.empty(sign.shape, device=sign.device, dtype=torch.float32)
    total = output.numel()
    _half_sign_projector_kernel[(triton.cdiv(total, 4096),)](
        sign, output, total, n=sign.shape[-1], BLOCK=4096,
        num_warps=8, num_stages=1,
    )
    return output


@torch.no_grad()
def shifted_projector(sign: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(sign)
    total = output.numel()
    _shifted_sign_projector_kernel[(triton.cdiv(total, 4096),)](
        sign, shift, output, total, n=sign.shape[-1], BLOCK=4096,
        num_warps=8, num_stages=1,
    )
    return output


def compile_variant(original, new_name: str, old: str, new: str, extras: dict):
    source = inspect.getsource(original)
    source = source.replace(
        f"def {original.__name__}(", f"def {new_name}(", 1
    )
    if source.count(old) != 1:
        raise RuntimeError(f"{original.__name__} fusion template changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace.update(extras)
    exec(source, namespace)
    return namespace[new_name]


RANK_VARIANT = compile_variant(
    ORIGINAL_RANK_ROOT,
    "_bw463_rank_root",
    "low_projector = 0.5 * (eye - sign.to(torch.float32))",
    "low_projector = _bw463_half_projector(sign)",
    {"_bw463_half_projector": half_projector},
)


LAP_OLD = '''    sign = sign - shift[:, None, None] * eye
    for _ in range(shifted_refine_iterations):
        square = sign @ sign
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    low_projector = 0.5 * (eye - sign)'''
LAP_NEW = '''    if shifted_refine_iterations == 0:
        low_projector = _bw463_shifted_projector(sign, shift)
    else:
        sign = sign - shift[:, None, None] * eye
        for _ in range(shifted_refine_iterations):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        low_projector = 0.5 * (eye - sign)'''
LAP_VARIANT = compile_variant(
    ORIGINAL_LAP_ROOT,
    "_bw463_lap_root",
    LAP_OLD,
    LAP_NEW,
    {"_bw463_shifted_projector": shifted_projector},
)


@contextlib.contextmanager
def patched() -> Iterator[None]:
    rank = sub._rankdef_positive384_root_split_one_sided
    lap = sub.reuse_zero_root_split
    sub._rankdef_positive384_root_split_one_sided = RANK_VARIANT
    sub.reuse_zero_root_split = LAP_VARIANT
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = rank
        sub.reuse_zero_root_split = lap


def matrix_for(spec, declared_seed: int | None = None):
    _, batch, n, cond, seed, case = spec
    selected = seed if declared_seed is None else declared_seed
    return generate_input(batch, n, cond, benchmark_input_seed(selected), case)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    for function in (baseline, candidate, candidate, baseline):
        output = function(); del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            sample = elapsed(function)
            samples[name].append(sample); local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "reduction_percent": 100.0 * (1.0 - candidate_time / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def capture_root_inputs():
    captured: dict[str, Any] = {}
    rank_matrix = matrix_for(RANKDEF_SPEC)
    original = sub._rankdef_positive384_root_split_one_sided
    def rank_wrapper(data):
        captured["rank_input"] = data.clone()
        return original(data)
    sub._rankdef_positive384_root_split_one_sided = rank_wrapper
    try: sub.custom_kernel(rank_matrix); torch.cuda.synchronize()
    finally: sub._rankdef_positive384_root_split_one_sided = original

    lap_matrix = matrix_for(LAPACK_SPEC)
    original_lap = sub.reuse_zero_root_split
    def lap_wrapper(data, **kwargs):
        captured["lap_input"] = data.clone()
        captured["lap_kwargs"] = dict(kwargs)
        return original_lap(data, **kwargs)
    sub.reuse_zero_root_split = lap_wrapper
    try: sub.custom_kernel(lap_matrix); torch.cuda.synchronize()
    finally: sub.reuse_zero_root_split = original_lap
    captured["rank_parent"] = rank_matrix
    captured["lap_parent"] = lap_matrix
    return captured


_CAPTURE: dict[str, torch.Tensor] = {}


def _capture_rank(sign, eye):
    _CAPTURE["rank_sign"] = sign.clone()
    return 0.5 * (eye - sign.to(torch.float32))


def _capture_lap_shift(sign, shift, eye):
    _CAPTURE["lap_sign"] = sign.clone()
    _CAPTURE["lap_shift"] = shift.clone()
    return sign - shift[:, None, None] * eye


RANK_CAPTURE = compile_variant(
    ORIGINAL_RANK_ROOT, "_bw463_capture_rank",
    "low_projector = 0.5 * (eye - sign.to(torch.float32))",
    "low_projector = _bw463_capture_rank_hook(sign, eye)",
    {"_bw463_capture_rank_hook": _capture_rank},
)
LAP_CAPTURE = compile_variant(
    ORIGINAL_LAP_ROOT, "_bw463_capture_lap",
    "sign = sign - shift[:, None, None] * eye",
    "sign = _bw463_capture_lap_shift_hook(sign, shift, eye)",
    {"_bw463_capture_lap_shift_hook": _capture_lap_shift},
)


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = parent_call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def evaluate(stage_pairs: int, parent_pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default: raise RuntimeError("BW463 requires default stream")
    captured = capture_root_inputs()
    rank_input = captured["rank_input"]
    lap_input = captured["lap_input"]
    lap_kwargs = captured["lap_kwargs"]

    RANK_CAPTURE(rank_input); LAP_CAPTURE(lap_input, **lap_kwargs)
    torch.cuda.synchronize()
    rank_sign = _CAPTURE["rank_sign"]
    lap_sign, lap_shift = _CAPTURE["lap_sign"], _CAPTURE["lap_shift"]
    rank_eye = torch.eye(384, device=rank_sign.device).expand(rank_sign.shape[0], -1, -1)
    lap_eye = torch.eye(512, device=lap_sign.device).expand(lap_sign.shape[0], -1, -1)

    rank_prod = 0.5 * (rank_eye - rank_sign.to(torch.float32))
    rank_cand = half_projector(rank_sign)
    lap_prod = 0.5 * (lap_eye - (lap_sign - lap_shift[:, None, None] * lap_eye))
    lap_cand = shifted_projector(lap_sign, lap_shift)
    torch.cuda.synchronize()
    stage = {
        "rankdef_projector": {
            "shape": list(rank_sign.shape),
            "max_abs_diff": float((rank_cand-rank_prod).abs().amax().item()),
            "timing": paired(
                lambda: 0.5*(rank_eye-rank_sign.to(torch.float32)),
                lambda: half_projector(rank_sign), stage_pairs),
        },
        "lapack_shift_projector": {
            "shape": list(lap_sign.shape),
            "max_abs_diff": float((lap_cand-lap_prod).abs().amax().item()),
            "timing": paired(
                lambda: 0.5*(lap_eye-(lap_sign-lap_shift[:,None,None]*lap_eye)),
                lambda: shifted_projector(lap_sign,lap_shift), stage_pairs),
        },
    }
    roots = {
        "rankdef512": paired(
            lambda: ORIGINAL_RANK_ROOT(rank_input),
            lambda: RANK_VARIANT(rank_input), stage_pairs),
        "lapack512": paired(
            lambda: ORIGINAL_LAP_ROOT(lap_input, **lap_kwargs),
            lambda: LAP_VARIANT(lap_input, **lap_kwargs), stage_pairs),
    }
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current":current,"default":default},
        "candidate":"fused_sign_to_projector_roots",
        "stage":stage,"root_split":roots,"parents":None,"rotations":None,
        "submission_modified":False,
    }
    print("stage", stage, "roots", roots, flush=True)
    if min(row["speedup"] for row in roots.values()) < 1.005:
        result["decision"]="close: both root splits did not clear 0.5%"
        return result

    parents = {}
    for label, matrix in (("rankdef512",captured["rank_parent"]),("lapack512",captured["lap_parent"])):
        parents[label]={"checker":check_parent(matrix),"timing":paired(
            lambda matrix=matrix:parent_call(matrix,False),
            lambda matrix=matrix:parent_call(matrix,True),parent_pairs)}
        print("parent",label,parents[label],flush=True)
    result["parents"]=parents
    rotations={}
    for spec in CASES:
        rows=[]
        for global_seed in ROTATION_GLOBAL_SEEDS:
            declared=_combine(spec[4],global_seed); matrix=matrix_for(spec,declared)
            checked=check_parent(matrix); rows.append({"global_seed":global_seed,
                "declared_seed":declared,"actual_seed":benchmark_input_seed(declared),
                "checker":checked})
            print("rotation",spec[0],global_seed,checked["passed"],flush=True)
        rotations[spec[0]]=rows
    result["rotations"]=rotations
    checks=all(v["checker"]["passed"] for v in parents.values()) and all(
        r["checker"]["passed"] for rows in rotations.values() for r in rows)
    gains=[v["timing"]["speedup"] for v in parents.values()]
    result["decision"]=("promote for integration audit" if checks and
        max(gains)>=1.005 and min(gains)>=0.998 else
        "close: correctness, gain, or cross-parent regression gate failed")
    return result


def main() -> None:
    parser=argparse.ArgumentParser();parser.add_argument("--stage-pairs",type=int,default=21)
    parser.add_argument("--parent-pairs",type=int,default=25)
    parser.add_argument("--output",type=Path,default=ROOT/"results"/"bw463_root_projector_fusion.json")
    args=parser.parse_args()
    if args.parent_pairs<20:raise ValueError("need 20+ parent pairs")
    result=evaluate(args.stage_pairs,args.parent_pairs);args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"decision":result["decision"],"stage":result["stage"],"root_split":result["root_split"],"parents":result["parents"]},indent=2))


if __name__=="__main__":main()
