"""Fresh nested phase profile of the pooled mixed512 dense/PSD specialist."""

from __future__ import annotations

import hashlib
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = (
    "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
)
DECLARED_SEED = 770001
REPEATS = 9


def require_hash(stage: str) -> None:
    actual = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


@torch.no_grad()
def capture_unified_input(actual: torch.Tensor) -> torch.Tensor:
    original = sub.mixed_dense_fast
    captured = {}

    def wrapper(matrix: torch.Tensor, *, hybrid_solver=None):
        captured["matrix"] = matrix.detach().clone()
        return original(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = wrapper
    try:
        output = sub.custom_kernel(actual)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = original
    if "matrix" not in captured:
        raise RuntimeError("mixed_dense_fast was not called")
    return captured["matrix"]


class Timeline:
    def __init__(self):
        self.names = ["begin"]
        self.events = [torch.cuda.Event(enable_timing=True)]
        self.events[0].record()

    def mark(self, name: str) -> None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.names.append(name)
        self.events.append(event)

    def measurements(self) -> dict[str, float]:
        self.events[-1].synchronize()
        rows = {}
        for name, begin, end in zip(
            self.names[1:], self.events[:-1], self.events[1:]
        ):
            rows[name] = float(begin.elapsed_time(end))
        rows["total"] = float(self.events[0].elapsed_time(self.events[-1]))
        return rows


@torch.no_grad()
def profiled_dense(matrix: torch.Tensor):
    batch = matrix.shape[0]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    timeline = Timeline()
    try:
        basis = matrix @ matrix[:, :, :320]
        timeline.mark("outer_krylov_gemm")
        basis = sub.normalize_columns_(basis)
        timeline.mark("outer_normalize")
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        timeline.mark("mixed_qr_active")
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        left = top.mT @ matrix
        timeline.mark("projected_left_gemm")
        projected = left @ top
        timeline.mark("projected_right_gemm")
        del left

        rotation = torch.empty_like(projected)
        top_values = torch.empty(
            (batch, 320), device=matrix.device, dtype=torch.float32
        )
        saved = torch.empty_like(projected)
        diagonal = torch.empty_like(top_values)
        off_diagonal = torch.empty_like(top_values)
        timers = torch.empty(
            (batch, 5), device=matrix.device, dtype=torch.int64
        )
        sub._e147_reduce320_kernel().launch(
            (batch, 1, 1),
            (1024, 1, 1),
            (projected, saved, diagonal, off_diagonal, timers),
            shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
        timeline.mark("owned_n320_reduce")
        sub._e147_solve320_kernel().launch(
            (batch * 2, 1, 1),
            (512, 1, 1),
            (
                saved,
                diagonal,
                off_diagonal,
                rotation,
                top_values,
                timers,
            ),
            shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
        )
        timeline.mark("owned_n320_solve")
        rotation = sub._tensor_wy_backtransform_saved_(rotation, saved)
        timeline.mark("owned_n320_replay")

        top = top @ rotation
        timeline.mark("outer_top_backmultiply")
        vectors, values = sub._e159_dense512_merge(top, tail, top_values)
        timeline.mark("outer_merge")
        gram = vectors.mT @ vectors
        timeline.mark("outer_newton_gram")
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        timeline.mark("outer_newton_affine")
        vectors = vectors @ gram
        timeline.mark("outer_newton_apply")
        return (vectors, values), timeline
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")

    actual = generate_input(
        640,
        512,
        2,
        benchmark_input_seed(DECLARED_SEED),
        "mixed",
    )
    unified = capture_unified_input(actual)
    if unified.shape != (331, 512, 512):
        raise RuntimeError(f"expected pooled (331,512,512), got {unified.shape}")
    require_hash("after_capture")

    production = sub.mixed_dense_fast(unified)
    profiled, timeline = profiled_dense(unified)
    timeline.measurements()
    checks = {
        "production": check_implementation(unified, production),
        "profiled_replica": check_implementation(unified, profiled),
        "values_max_abs": float(
            (production[1] - profiled[1]).abs().amax().item()
        ),
        "vectors_max_abs": float(
            (production[0] - profiled[0]).abs().amax().item()
        ),
    }
    del production, profiled

    for _ in range(3):
        output, warm_timeline = profiled_dense(unified)
        warm_timeline.measurements()
        del output
    samples: dict[str, list[float]] = {}
    for repeat in range(REPEATS):
        clear_l2_cache()
        output, current_timeline = profiled_dense(unified)
        measurements = current_timeline.measurements()
        del output
        for name, value in measurements.items():
            samples.setdefault(name, []).append(value)
        print(f"repeat={repeat + 1}/{REPEATS} {measurements}", flush=True)

    medians = {
        name: statistics.median(values) for name, values in samples.items()
    }
    props = torch.cuda.get_device_properties(device)
    print(
        {
            "submission_sha256": EXPECTED_HASH,
            "device": props.name,
            "uuid": str(props.uuid),
            "logical_device": device,
            "default_stream_verified": True,
            "unified_shape": list(unified.shape),
            "checks": checks,
            "phase_medians_ms": medians,
            "phase_samples_ms": samples,
        },
        flush=True,
    )
    require_hash("finish")


if __name__ == "__main__":
    main()
