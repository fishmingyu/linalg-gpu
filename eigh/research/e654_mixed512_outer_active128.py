"""Complete 512x128 QR for mixed512's outer null/positive split."""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "f00baf90c513f060726f1beccf3ff978bf0deda1938eedc49cc0c03dc018eba9"
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_LOW = sub._e212_mixed_lowrank512


def compact_panel_source(total_rows, active, specs):
    source = sub._N512_GAU_PANEL_SOURCE
    anchors = (
        '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;''',
        '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;''',
    )
    names = []
    for index, rows, width, name in specs:
        old = anchors[index]
        launch = (width // 8) * 32
        new = f'''__launch_bounds__({launch}, 1)
void {name}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS={rows}, COLS={width}, N={active};'''
        if source.count(old) != 1:
            raise RuntimeError("panel anchor changed")
        source = source.replace(old, new, 1)
        names.append(name)
    source = (
        source.replace(
            "input += batch * N * N;",
            f"input += batch * {total_rows} * {active};",
        )
        .replace(
            "output += batch * N * N;",
            f"output += batch * {total_rows} * {active};",
        )
        .replace("tau += batch * N;", f"tau += batch * {active};")
    )
    return source, names


def dependency(v16, tau, width):
    raw = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
    if width == 32:
        gram = torch.zeros((raw.shape[0], 64, 64), device=raw.device)
        gram[:, :32, :32] = raw
        padded_tau = torch.zeros((raw.shape[0], 64), device=raw.device)
        padded_tau[:, :32] = tau
        triangular = torch.empty_like(gram)
        sub._active352_t64_kernel().launch(
            (raw.shape[0], 1, 1),
            (512, 1, 1),
            (gram, padded_tau, triangular, int(padded_tau.stride(0))),
            shared_mem=36864,
        )
        return triangular[:, :32, :32]
    triangular = torch.empty_like(raw)
    _, t96 = sub._n352_gau_t_kernels()
    t96.launch(
        (raw.shape[0], 1, 1),
        (512, 1, 1),
        (raw, tau, triangular, int(tau.stride(0))),
        shared_mem=36864,
    )
    middle = raw[:, 64:, :64] @ triangular[:, :64, :64]
    torch.baddbmm(
        triangular[:, 64:, :64],
        triangular[:, 64:, 64:],
        middle,
        beta=0.0,
        alpha=-1.0,
        out=triangular[:, 64:, :64],
    )
    return triangular


def batched_identity(batch, n, device):
    result = torch.empty((batch, n, n), device=device)
    total = result.numel()
    sub._e162_batched_identity512_kernel[(sub.triton.cdiv(total, 1024),)](
        result,
        total,
        N=n,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return result


@sub.memo(maxsize=1)
def panels512x128():
    source, names = compact_panel_source(
        512,
        128,
        (
            (0, 512, 96, "e654_active128_p0_96"),
            (1, 416, 32, "e654_active128_p1_32"),
        ),
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@torch.no_grad()
def active512x128(matrix):
    batch, rows, active = matrix.shape
    if (rows, active) != (512, 128) or not matrix.is_contiguous():
        raise ValueError(matrix.shape)
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for panel, width in zip(panels512x128(), (96, 32)):
            panel_rows = rows - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panel.launch(
                (batch, 1, 1),
                ((width // 8) * 32, 1, 1),
                (
                    source[:, offset:, offset : offset + width],
                    h[:, offset:, offset : offset + width],
                    tau[:, offset : offset + width],
                    v32,
                    v16,
                ),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            triangular = dependency(
                v16, tau[:, offset : offset + width], width
            )
            nodes.append((offset, v32, triangular))
            if offset + width < active:
                trailing_input = source[:, offset:, offset + width : active]
                trailing_output = h[:, offset:, offset + width : active]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input,
                    v16,
                    transformed.half(),
                    beta=1.0,
                    alpha=-1.0,
                    out=trailing_output,
                    out_dtype=torch.float32,
                )
            source = h
            offset += width
        q = batched_identity(batch, rows, matrix.device)
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            transformed = (
                triangular.mT @ v32.mT
                if first and offset
                else triangular.mT @ (v32.mT @ active_q)
            )
            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )
            first = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


def build_candidate():
    source = inspect.getsource(ORIGINAL_LOW)
    source = source.replace(
        "def _e212_mixed_lowrank512(", "def _e654_mixed_lowrank512(", 1
    )
    old = '''        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            else:
                null = _rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )
        positive = _rankdef_householder_complement(null)
'''
    new = '''        for checkpoint in range(3):
            null = projector @ null
            if checkpoint == 0:
                null = normalize_columns_(null)
            elif checkpoint == 1:
                null = _rankdef_cqr128(
                    null, ridge=1.0e-7, gram_precision="high"
                )
        complete = _e654_active512x128(null.contiguous())
        null = complete[:, :, :128]
        positive = complete[:, :, 128:]
'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank outer split anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_e654_active512x128"] = active512x128
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["_e654_mixed_lowrank512"]


CANDIDATE_LOW = build_candidate()


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 770001
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


def lowrank_group(data):
    mask = sub.mixed_profile_masks(data)["lowrank"]
    return data[mask].contiguous(), int(mask.sum().item())


@contextlib.contextmanager
def variant(candidate):
    sub._e212_mixed_lowrank512 = CANDIDATE_LOW if candidate else ORIGINAL_LOW
    try:
        yield
    finally:
        sub._e212_mixed_lowrank512 = ORIGINAL_LOW


@torch.no_grad()
def stage(matrix, candidate):
    return (CANDIDATE_LOW if candidate else ORIGINAL_LOW)(matrix)


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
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


def paired(functions, pairs):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = tuple(functions) if index % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = matrix_for()
    lowrank, count = lowrank_group(data)
    candidate_stage = stage(lowrank, True)
    candidate_parent = parent(data, True)
    result = {
        "experiment": "E654 mixed512 outer 512x128 complete QR",
        "source_hash": EXPECTED_HASH,
        "count": count,
        "checks": {
            "stage": check_implementation(lowrank, candidate_stage),
            "parent": check_implementation(data, candidate_parent),
        },
        "stage24": paired(
            {
                "production": lambda: stage(lowrank, False),
                "candidate": lambda: stage(lowrank, True),
            },
            24,
        ),
        "rotations": [],
        "parent32": None,
    }
    if all(check[0] for check in result["checks"].values()):
        for seed in ROTATIONS:
            rotated = matrix_for(seed)
            local, local_count = lowrank_group(rotated)
            stage_output = stage(local, True)
            parent_output = parent(rotated, True)
            row = {
                "seed": seed,
                "count": local_count,
                "stage": check_implementation(local, stage_output),
                "parent": check_implementation(rotated, parent_output),
            }
            result["rotations"].append(row)
            print(seed, row, flush=True)
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(row["stage"][0] and row["parent"][0] for row in result["rotations"])
    )
    if rotations_ok and result["stage24"]["paired_saving_ms"] > 0.2:
        result["parent32"] = paired(
            {
                "production": lambda: parent(data, False),
                "candidate": lambda: parent(data, True),
            },
            32,
        )
    result["promote"] = bool(
        rotations_ok
        and result["parent32"] is not None
        and result["parent32"]["paired_saving_ms"] > 0.2
        and result["parent32"]["wins"] >= 24
    )
    result["source_hash_after"] = source_hash()
    (ROOT / "results/e654_mixed512_outer_active128.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps({
        "stage": result["stage24"],
        "parent": result["parent32"],
        "promote": result["promote"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
