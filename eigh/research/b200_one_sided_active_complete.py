"""B200 screen for small active complete-QR one-sided split ownership.

Research only: this module never edits ``submission.py``.  It specializes the
existing CUDA Householder panel source for the exact compact workspaces used by
rankdef512 and LAPACK-even512, then monkey-patches their one-sided splitters.
The final range CQR and the separate Householder-complement solve become one
complete QR whose reflector replay owns both subspaces.
"""

from __future__ import annotations

import argparse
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


EXPECTED_HASH = "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
ACTUAL_SEEDS = {"rankdef512": 770003, "lapack512": 780001}
ROTATIONS = (17, 5907, 99173, 20260703)
ACTIVE_CAPTURE = None


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment():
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
        raise RuntimeError("candidate must run on the default CUDA stream")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def _panel_anchor(index):
    anchors = (
        '''__launch_bounds__(384, 1)
void qr2_gau_n512_p0(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=512, COLS=96, N=512;''',
        '''__launch_bounds__(384, 1)
void qr2_gau_n512_p1(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {
  constexpr int ROWS=416, COLS=96, N=512;''',
    )
    return anchors[index]


def _compact_panel_source(total_rows, active, specs):
    """Retarget selected production panels to a compact rectangular pitch."""
    source = sub._N512_GAU_PANEL_SOURCE
    names = []
    for index, rows, width, name in specs:
        old = _panel_anchor(index)
        launch = (width // 8) * 32
        new = f'''__launch_bounds__({launch}, 1)
void {name}(const float* input, float* output, float* tau, float* v_fp32, __half* v_fp16) {{
  constexpr int ROWS={rows}, COLS={width}, N={active};'''
        if source.count(old) != 1:
            raise RuntimeError(f"panel template {index} changed")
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


@sub.memo(maxsize=1)
def _active192_panels():
    source, names = _compact_panel_source(
        384,
        192,
        (
            (0, 384, 96, "b200_active192_p0_96"),
            (1, 288, 96, "b200_active192_p1_96"),
        ),
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@sub.memo(maxsize=1)
def _active96_panels():
    source, names = _compact_panel_source(
        192, 96, ((0, 192, 96, "b200_active96_p0_96"),)
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


@sub.memo(maxsize=1)
def _active128_panels():
    source, names = _compact_panel_source(
        256,
        128,
        (
            (0, 256, 96, "b200_active128_p0_96"),
            (1, 160, 32, "b200_active128_p1_32"),
        ),
    )
    image = sub._fast_nvrtc_compile(source, names[0])
    return tuple(sub.CUDAKernel(image, name) for name in names)


def _batched_identity(batch, n, device):
    result = torch.empty((batch, n, n), device=device, dtype=torch.float32)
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


def _dependency(v16, tau, width):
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
    if width != 96:
        raise ValueError(width)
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


@torch.no_grad()
def active_complete(matrix):
    """Return a complete Q for one of the three fixed active shapes."""
    if ACTIVE_CAPTURE is not None:
        ACTIVE_CAPTURE.setdefault(
            tuple(matrix.shape[1:]), matrix.detach().clone()
        )
    batch, rows, active = matrix.shape
    key = (rows, active)
    configurations = {
        (384, 192): ((96, 96), _active192_panels),
        (192, 96): ((96,), _active96_panels),
        (256, 128): ((96, 32), _active128_panels),
    }
    if key not in configurations or not matrix.is_contiguous():
        raise ValueError(f"unsupported/non-contiguous active shape {matrix.shape}")
    widths, panel_accessor = configurations[key]
    panels = panel_accessor()
    source = matrix
    h = torch.empty_like(matrix)
    tau = torch.zeros((batch, active), device=matrix.device)
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for panel, width in zip(panels, widths):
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
            triangular = _dependency(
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

        q = _batched_identity(batch, rows, matrix.device)
        first = True
        for offset, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:] if offset else q
            if first and offset:
                transformed = triangular.mT @ v32.mT
            else:
                transformed = triangular.mT @ (v32.mT @ active_q)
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


ORIGINAL_RANK_ROOT = sub._rankdef_positive384_root_split_one_sided
ORIGINAL_RANK_CHILD = sub._rankdef_positive192_child_split_one_sided
ORIGINAL_LAPACK_CHILD = sub._lapack_even_child_one_sided256


def _clone(function, name, old, new):
    source = inspect.getsource(function)
    declaration = f"def {function.__name__}("
    if source.count(declaration) != 1 or source.count(old) != 1:
        raise RuntimeError(f"route anchor changed for {function.__name__}")
    source = source.replace(declaration, f"def {name}(", 1).replace(old, new, 1)
    namespace = dict(sub.__dict__)
    namespace["_b200_active_complete"] = active_complete
    exec(compile(source, __file__, "exec"), namespace)
    return namespace[name]


RANK_ROOT_OLD = '''    for iteration in range(3):
        low = operator @ low
        if iteration == 2:
            low = _rankdef_cqr192(
                low, ridge=1.0e-6, gram_precision="high"
            )
        else:
            low = normalize_columns_(low)

    high = _rankdef_householder_complement(low)
    split_basis = torch.cat((low, high), dim=-1)
'''
RANK_ROOT_NEW = '''    for iteration in range(3):
        low = operator @ low
        if iteration != 2:
            low = normalize_columns_(low)

    split_basis = _b200_active_complete(low.contiguous())
'''

RANK_CHILD_OLD = '''    for _ in range(2):
        low = _rankdef_cqr96(
            low_operator @ low,
            ridge=1.0e-6,
            gram_precision="high",
        )
    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=-1)
'''
RANK_CHILD_NEW = '''    low = _rankdef_cqr96(
        low_operator @ low,
        ridge=1.0e-6,
        gram_precision="high",
    )
    low = low_operator @ low
    basis = _b200_active_complete(low.contiguous())
'''

LAPACK_CHILD_OLD = '''    for _ in range(1, 4):
        low = low_operator @ low
        low = _lapack_child_cqr128(low)

    high = _rankdef_householder_complement(low)
    basis = torch.cat((low, high), dim=2)
'''
LAPACK_CHILD_NEW = '''    for iteration in range(1, 4):
        low = low_operator @ low
        if iteration != 3:
            low = _lapack_child_cqr128(low)

    basis = _b200_active_complete(low.contiguous())
'''


CANDIDATE_RANK_ROOT = _clone(
    ORIGINAL_RANK_ROOT,
    "_b200_rank_root_active_complete",
    RANK_ROOT_OLD,
    RANK_ROOT_NEW,
)
CANDIDATE_RANK_CHILD = _clone(
    ORIGINAL_RANK_CHILD,
    "_b200_rank_child_active_complete",
    RANK_CHILD_OLD,
    RANK_CHILD_NEW,
)
CANDIDATE_LAPACK_CHILD = _clone(
    ORIGINAL_LAPACK_CHILD,
    "_b200_lapack_child_active_complete",
    LAPACK_CHILD_OLD,
    LAPACK_CHILD_NEW,
)


@contextmanager
def patched(route=None, capture=None):
    global ACTIVE_CAPTURE
    if route == "rankdef512":
        sub._rankdef_positive384_root_split_one_sided = CANDIDATE_RANK_ROOT
        sub._rankdef_positive192_child_split_one_sided = CANDIDATE_RANK_CHILD
    elif route == "lapack512":
        sub._lapack_even_child_one_sided256 = CANDIDATE_LAPACK_CHILD
    ACTIVE_CAPTURE = capture
    try:
        yield
    finally:
        sub._rankdef_positive384_root_split_one_sided = ORIGINAL_RANK_ROOT
        sub._rankdef_positive192_child_split_one_sided = ORIGINAL_RANK_CHILD
        sub._lapack_even_child_one_sided256 = ORIGINAL_LAPACK_CHILD
        ACTIVE_CAPTURE = None


def matrix_for(route, seed=None):
    declared = ACTUAL_SEEDS[route]
    if seed is not None:
        declared = _combine(declared, seed)
    combined = benchmark_input_seed(declared)
    if route == "rankdef512":
        return generate_input(640, 512, 0, combined, "rankdef")
    return generate_input(
        640, 512, 0, combined, "lapack_dense_even_spectrum"
    )


@torch.no_grad()
def parent(data, route, candidate):
    if candidate:
        with patched(route):
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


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


def paired(functions, repeats):
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    deltas = []
    for repeat in range(repeats):
        order = tuple(functions) if repeat % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            value = elapsed(functions[name])
            samples[name].append(value)
            row[name] = value
        deltas.append(row["production"] - row["candidate"])
    return {
        "samples_ms": samples,
        "median_ms": {name: statistics.median(items) for name, items in samples.items()},
        "median_paired_saving_ms": statistics.median(deltas),
        "wins": sum(value > 0.0 for value in deltas),
        "pairs": len(deltas),
        "paired_savings_ms": deltas,
    }


def baseline_dependency(matrix):
    rows, active = matrix.shape[1:]
    if (rows, active) == (384, 192):
        low = sub._rankdef_cqr192(matrix, ridge=1.0e-6, gram_precision="high")
    elif (rows, active) == (192, 96):
        low = sub._rankdef_cqr96(matrix, ridge=1.0e-6, gram_precision="high")
    elif (rows, active) == (256, 128):
        low = sub._lapack_child_cqr128(matrix)
    else:
        raise ValueError(matrix.shape)
    return torch.cat((low, sub._rankdef_householder_complement(low)), dim=-1)


@torch.no_grad()
def run(args):
    device = assert_environment()
    result = {
        "submission_sha256": EXPECTED_HASH,
        "device": device,
        "default_stream_only": True,
        "candidate": "compact active complete QR replaces final CQR + complement",
        "routes": {},
    }
    for route in ("rankdef512", "lapack512"):
        data = matrix_for(route)
        capture = {}
        with patched(route, capture):
            candidate_output = sub.custom_kernel(data)
        production_output = sub.custom_kernel(data)
        candidate_check = check_implementation(data, candidate_output)
        production_check = check_implementation(data, production_output)
        stages = {}
        for shape, raw in capture.items():
            stage = paired(
                {
                    "production": lambda raw=raw: baseline_dependency(raw),
                    "candidate": lambda raw=raw: active_complete(raw),
                },
                args.stage_pairs,
            )
            basis = active_complete(raw)
            identity = torch.eye(shape[0], device=raw.device)
            stage["candidate_orthogonality_max"] = float(
                (basis.mT @ basis - identity).abs().amax().item()
            )
            stages[f"{shape[0]}x{shape[1]}"] = stage
        parent_timing = paired(
            {
                "production": lambda: parent(data, route, False),
                "candidate": lambda: parent(data, route, True),
            },
            args.screen_pairs,
        )
        result["routes"][route] = {
            "input_shape": list(data.shape),
            "production_checker": production_check,
            "candidate_checker": candidate_check,
            "stage": stages,
            "parent_screen": parent_timing,
        }
        print(
            f"{route}: check={candidate_check[0]} "
            f"saving={parent_timing['median_paired_saving_ms']:.6f}ms "
            f"wins={parent_timing['wins']}/{parent_timing['pairs']}",
            flush=True,
        )
        del data, candidate_output, production_output

    eligible = [
        route
        for route, row in result["routes"].items()
        if row["candidate_checker"][0]
        and row["parent_screen"]["median_paired_saving_ms"] >= 0.5
    ]
    result["eligible_for_formal_gate"] = eligible
    result["decision"] = (
        "PROMOTE_TO_STAGE24_ROTATIONS" if eligible else "NO_GO_SCREEN"
    )
    result["source_hash_after"] = source_hash()
    if result["source_hash_after"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during research run")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=12)
    parser.add_argument("--screen-pairs", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_one_sided_active_complete_screen.json",
    )
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "eligible": result["eligible_for_formal_gate"]}, indent=2))


if __name__ == "__main__":
    main()
