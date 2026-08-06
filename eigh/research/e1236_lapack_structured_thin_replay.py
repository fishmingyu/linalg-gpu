"""E1236: exploit untouched identity columns in LAPACK thin-Q replay.

At reverse panel replay, the first ``width`` active columns are still columns
of the identity: later Householder panels start strictly below/right of them.
Therefore ``V.T @ Q_head`` is exactly ``V[:width].T`` and only the already
modified trailing columns need the expensive ``V.T @ Q_tail`` GEMM.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "30db6df4f40595e52714820c3755cd32246de0b65dc008c65782af75fd8ca01c"
OUTPUT = ROOT / "results/e1236_lapack_structured_thin_replay.json"
ORIGINAL = sub._e1233_lapack_active256_thin
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def structured_thin(matrix: torch.Tensor) -> torch.Tensor:
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError("structured thin QR expects contiguous Bx512x256")
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = sub._lapack_active256_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panels[index].launch(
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
            gram = torch.bmm(v16.mT, v16, out_dtype=torch.float32)
            triangular = torch.empty_like(gram)
            if width == 64:
                t64.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1),
                    (512, 1, 1),
                    (
                        gram,
                        tau[:, offset : offset + width],
                        triangular,
                        int(tau.stride(0)),
                    ),
                    shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64],
                    triangular[:, 64:, 64:],
                    middle,
                    beta=0.0,
                    alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, width, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width : 256]
                trailing_output = h[:, offset:, offset + width : 256]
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

        q = torch.empty((batch, 512, 256), device=matrix.device)
        total = q.numel()
        sub._e1233_lapack_thin_identity_kernel[
            (sub.triton.cdiv(total, 4096),)
        ](
            q,
            total,
            BLOCK=4096,
            num_warps=8,
            num_stages=1,
        )
        for offset, width, v32, triangular in reversed(nodes):
            active_q = q[:, offset:, offset:]
            # Later panels start at offset+width, hence these head columns
            # are still exact identity columns at this point in the replay.
            head = triangular.mT @ v32[:, :width, :].mT
            if active_q.shape[-1] > width:
                tail_q = active_q[:, :, width:]
                tail = triangular.mT @ (v32.mT @ tail_q)
                transformed = torch.cat((head, tail), dim=-1)
            else:
                transformed = head
            torch.baddbmm(
                active_q,
                v32,
                transformed,
                beta=1.0,
                alpha=-1.0,
                out=active_q,
            )
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled: bool, audit: bool = False):
    calls = {"fallback_rows": 0}

    def safe(data):
        calls["fallback_rows"] += int(data.shape[0])
        return ORIGINAL_SAFE(data)

    sub._e1233_lapack_active256_thin = structured_thin if enabled else ORIGINAL
    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield calls
    finally:
        sub._e1233_lapack_active256_thin = ORIGINAL
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


def matrix(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def capture_root(data):
    captured = []

    def wrapper(value):
        captured.append(value.detach().clone())
        return ORIGINAL(value)

    sub._e1233_lapack_active256_thin = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e1233_lapack_active256_thin = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one root checkpoint, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def parent(data, enabled, audit=False):
    with patched(enabled, audit) as calls:
        output = sub.custom_kernel(data)
    return output, dict(calls)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    root = capture_root(data)
    old = ORIGINAL(root)
    new = structured_thin(root)
    numerical = {
        "max_abs_q_difference": float((old - new).abs().amax()),
        "candidate_gram_max_abs": float(
            (new.mT @ new - torch.eye(256, device=new.device)).abs().amax()
        ),
    }
    stage = paired(lambda: ORIGINAL(root), lambda: structured_thin(root), 32)
    candidate, calls = parent(data, True, True)
    checker = list(check_implementation(data, candidate))
    parent_timing = paired(
        lambda: parent(data, False)[0],
        lambda: parent(data, True)[0],
        32,
    )
    rotations = []
    decision = "NO_GO"
    if (
        checker[0]
        and calls["fallback_rows"] == 0
        and parent_timing["paired_saving_median_ms"] >= 0.20
    ):
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output, local = parent(rotated, True, True)
            check = list(check_implementation(rotated, output))
            rotations.append(
                {
                    "rotation": rotation,
                    "checker": check,
                    "fallback_rows": local["fallback_rows"],
                }
            )
            if not check[0] or local["fallback_rows"]:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1236 LAPACK structured thin-Q replay",
        "submission_sha256": EXPECTED,
        "numerical": numerical,
        "checker": checker,
        "fallback_rows": calls["fallback_rows"],
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
