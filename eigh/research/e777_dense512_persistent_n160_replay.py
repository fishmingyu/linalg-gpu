"""E777: fresh dense512 phase audit and persistent CUDA n160 WY replay.

Research only.  Production is hash locked and not edited.  The candidate does
not replace the n160 eigensolver: it keeps the current reduction, clustered
tridiagonal solve, compact-WY control construction, and outer corrections.
Only the five separate n160 Householder replay waves are replaced by a fixed
shape CUDA kernel.  Each CTA keeps 160x80 columns of Q resident in shared
memory while consuming all five panels, then writes Q once.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict
import functools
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
DECLARED_SEED = 1029
ROTATIONS = (17, 5907, 99173, 20260703)
N = 160
COLS = 80
PANEL = 32
PANELS = 5
THREADS = 256
Q_ELEMENTS = N * COLS
V_ELEMENTS = N * PANEL
T_ELEMENTS = PANEL * PANEL
PC_ELEMENTS = PANEL * COLS
SHARED_BYTES = (
    Q_ELEMENTS + V_ELEMENTS + T_ELEMENTS + 2 * PC_ELEMENTS
) * 4
NAME = "e777_n160_persistent_wy_ieee_c80"
STAGE_PAIRS = 24
PARENT_PAIRS = 32
GATE_MS = 0.50
OUTPUT = ROOT / "results/e777_dense512_persistent_n160_replay.json"
REPORT = ROOT / "results/e777_dense512_persistent_n160_replay.md"
LOG = ROOT / "results/e777_dense512_persistent_n160_replay.log"

ORIGINAL_REPLAY = sub._tensor_wy_backtransform_saved_
ORIGINAL_SPLIT = sub._e083_split320
ORIGINAL_SPLIT_IMPL = sub._e083_split320_impl
ORIGINAL_FINITE = sub._e083_finite_rows

_INNER_FAILED: list[torch.Tensor] = []
_FINAL_FAILED: list[torch.Tensor] = []


CUDA_SOURCE = rf'''
#include <cuda_runtime.h>

constexpr int N = {N};
constexpr int COLS = {COLS};
constexpr int PANEL = {PANEL};
constexpr int PANELS = {PANELS};
constexpr int Q_ELEMENTS = N * COLS;
constexpr int V_ELEMENTS = N * PANEL;
constexpr int T_ELEMENTS = PANEL * PANEL;
constexpr int PC_ELEMENTS = PANEL * COLS;

extern "C" __global__ __launch_bounds__(256, 2)
void {NAME}(
    float* __restrict__ q_global,
    const float* __restrict__ saved,
    const float* __restrict__ triangular,
    int batch) {{
  const int block = blockIdx.x;
  const int matrix = block >> 1;
  const int shard = block & 1;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;

  extern __shared__ __align__(16) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* v = q + Q_ELEMENTS;
  float* control = v + V_ELEMENTS;
  float* projection = control + T_ELEMENTS;
  float* transformed = projection + PC_ELEMENTS;

  float* q_matrix = q_global + (long long)matrix * N * N;
  const int column_start = shard * COLS;
  for (int index = tid; index < Q_ELEMENTS; index += blockDim.x) {{
    const int row = index / COLS;
    const int column = index - row * COLS;
    q[index] = q_matrix[(long long)row * N + column_start + column];
  }}
  __syncthreads();

  #pragma unroll 1
  for (int reverse = 0; reverse < PANELS; ++reverse) {{
    const int panel_id = PANELS - 1 - reverse;
    const int panel_start = panel_id * PANEL;
    const int panel_count = min(PANEL, N - 2 - panel_start);

    for (int index = tid; index < V_ELEMENTS; index += blockDim.x) {{
      const int row = index / PANEL;
      const int rank = index - row * PANEL;
      const bool active = rank < panel_count
          && row >= panel_start + 1 + rank;
      v[index] = active
          ? saved[(long long)matrix * N * N
                  + (long long)(panel_start + rank) * N + row]
          : 0.0f;
    }}
    for (int index = tid; index < T_ELEMENTS; index += blockDim.x) {{
      // Production stores control[row,column] at [column,row].
      control[index] = triangular[
          (long long)matrix * PANELS * PANEL * PANEL
          + panel_id * PANEL * PANEL + index];
    }}
    __syncthreads();

    for (int index = tid; index < PC_ELEMENTS; index += blockDim.x) {{
      const int rank = index / COLS;
      const int column = index - rank * COLS;
      float total = 0.0f;
      #pragma unroll 1
      for (int row = 0; row < N; ++row)
        total = fmaf(v[row * PANEL + rank], q[row * COLS + column], total);
      projection[index] = total;
    }}
    __syncthreads();

    for (int index = tid; index < PC_ELEMENTS; index += blockDim.x) {{
      const int row = index / COLS;
      const int column = index - row * COLS;
      float total = 0.0f;
      #pragma unroll
      for (int k = 0; k < PANEL; ++k) {{
        // memory [k,row] is mathematical control[row,k]
        total = fmaf(control[k * PANEL + row],
                     projection[k * COLS + column], total);
      }}
      transformed[index] = total;
    }}
    __syncthreads();

    for (int index = tid; index < Q_ELEMENTS; index += blockDim.x) {{
      const int row = index / COLS;
      const int column = index - row * COLS;
      float update = 0.0f;
      #pragma unroll
      for (int rank = 0; rank < PANEL; ++rank)
        update = fmaf(v[row * PANEL + rank],
                      transformed[rank * COLS + column], update);
      q[index] -= update;
    }}
    __syncthreads();
  }}

  for (int index = tid; index < Q_ELEMENTS; index += blockDim.x) {{
    const int row = index / COLS;
    const int column = index - row * COLS;
    q_matrix[(long long)row * N + column_start + column] = q[index];
  }}
}}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment(stage: str) -> dict:
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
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
            foreign.append({"pid": int(fields[0]), "memory_mib": fields[2]})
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
            "dense",
        ),
        declared,
    )


@functools.cache
def persistent_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(CUDA_SOURCE, NAME), NAME)


@torch.no_grad()
def persistent_replay(vectors: torch.Tensor, saved: torch.Tensor):
    if tuple(vectors.shape[-2:]) != (N, N):
        return ORIGINAL_REPLAY(vectors, saved)
    if not vectors.is_contiguous() or not saved.is_contiguous():
        raise ValueError("E777 requires contiguous n160 replay assets")
    batch = vectors.shape[0]
    triangular = torch.empty(
        (batch, PANELS, PANEL, PANEL),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, PANELS)](
        saved,
        triangular,
        N,
        PANELS,
        panel_width=PANEL,
        block_rows=PANEL,
        num_warps=4,
        num_stages=2,
    )
    persistent_kernel().launch(
        (batch * 2, 1, 1),
        (THREADS, 1, 1),
        (vectors, saved, triangular, batch),
        shared_mem=SHARED_BYTES,
    )
    return vectors


def record_inner_failed(mask: torch.Tensor) -> None:
    _INNER_FAILED.append(mask.detach().clone())


def build_capture_split_impl():
    source = inspect.getsource(ORIGINAL_SPLIT_IMPL).replace(
        "def _e083_split320_impl(",
        "def _e777_capture_split320_impl(",
        1,
    )
    source = source.replace(
        "_e083_split320_impl(\n                projected[failed].contiguous(),",
        "_e777_capture_split320_impl(\n                projected[failed].contiguous(),",
        1,
    )
    anchor = "        failed = ~finite\n        if bool(failed.any().item()):\n"
    replacement = (
        "        failed = ~finite\n"
        "        _e777_record_inner_failed(failed)\n"
        "        if bool(failed.any().item()):\n"
    )
    if source.count(anchor) != 1:
        raise RuntimeError("split finite-mask anchor changed")
    source = source.replace(anchor, replacement, 1)
    sub._e777_record_inner_failed = record_inner_failed
    exec(compile(source, __file__, "exec"), sub.__dict__)
    return sub._e777_capture_split320_impl


CAPTURE_SPLIT_IMPL = build_capture_split_impl()


@torch.no_grad()
def capture_split(projected: torch.Tensor):
    return CAPTURE_SPLIT_IMPL(projected, skip_first_checkpoint=True)


@torch.no_grad()
def capture_final_finite(vectors: torch.Tensor, values: torch.Tensor):
    finite = ORIGINAL_FINITE(vectors, values)
    _FINAL_FAILED.append((~finite).detach().clone())
    return finite


@contextlib.contextmanager
def mode(candidate: bool, *, capture_masks: bool = False):
    if capture_masks:
        _INNER_FAILED.clear()
        _FINAL_FAILED.clear()
        sub._e083_split320 = capture_split
        sub._e083_finite_rows = capture_final_finite
    sub._tensor_wy_backtransform_saved_ = (
        persistent_replay if candidate else ORIGINAL_REPLAY
    )
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL_REPLAY
        sub._e083_split320 = ORIGINAL_SPLIT
        sub._e083_finite_rows = ORIGINAL_FINITE


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with mode(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def captured_parent(matrix: torch.Tensor, candidate: bool):
    with mode(candidate, capture_masks=True):
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        inner = [mask.clone() for mask in _INNER_FAILED]
        final = [mask.clone() for mask in _FINAL_FAILED]
    if len(inner) != 1:
        raise RuntimeError(f"expected one top-level inner mask, got {len(inner)}")
    if len(final) != 1:
        raise RuntimeError(f"expected one final mask, got {len(final)}")
    return output, inner[0], final[0]


@torch.no_grad()
def capture_assets(matrix: torch.Tensor):
    captures = []

    def wrapper(vectors: torch.Tensor, saved: torch.Tensor):
        if tuple(vectors.shape[-2:]) == (N, N):
            captures.append(
                {
                    "vectors": vectors.detach().clone(),
                    "saved": saved.detach().clone(),
                    "shape": list(vectors.shape),
                }
            )
        return ORIGINAL_REPLAY(vectors, saved)

    sub._tensor_wy_backtransform_saved_ = wrapper
    try:
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._tensor_wy_backtransform_saved_ = ORIGINAL_REPLAY
    if len(captures) != 1:
        raise RuntimeError(f"expected one n160 replay, got {len(captures)}")
    return output, captures[0]


class NestedRecorder:
    def __init__(self):
        self.events = defaultdict(list)
        self.originals = {}

    def wrap(self, name: str):
        original = getattr(sub, name)
        self.originals[name] = original

        def measured(*args, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = original(*args, **kwargs)
            end.record()
            self.events[name].append((begin, end))
            return output

        setattr(sub, name, measured)

    def install(self):
        for name in (
            "_e154_fused_n512_route",
            "_e083_dense512",
            "_e083_dense512_impl",
            "mixed_qr_active",
            "_e083_split320",
            "_e188_fused_n320_lanczos3",
            "_e083_potrf160",
            "_e106_trsm160_half2",
            "_e083_trsm160",
            "_rankdef_householder_complement",
            "_e107_eigh160",
            "_tensor_wy_backtransform_saved_",
            "_e159_dense512_merge",
            "_e083_finite_rows",
        ):
            self.wrap(name)
        original_factory = sub._e083_checkpoint_orthogonalizer160
        self.originals["_e083_checkpoint_orthogonalizer160"] = original_factory

        def factory(*args, **kwargs):
            function = original_factory(*args, **kwargs)

            def measured(*local_args, **local_kwargs):
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                output = function(*local_args, **local_kwargs)
                end.record()
                self.events["cqr160_inclusive"].append((begin, end))
                return output

            return measured

        sub._e083_checkpoint_orthogonalizer160 = factory

    def restore(self):
        for name, original in self.originals.items():
            setattr(sub, name, original)

    def result(self):
        torch.cuda.synchronize()
        rows = {}
        for name, events in self.events.items():
            samples = [float(a.elapsed_time(b)) for a, b in events]
            rows[name] = {
                "calls": len(samples),
                "sum_ms": sum(samples),
                "median_ms": statistics.median(samples),
                "samples_ms": samples,
            }
        return rows


@torch.no_grad()
def fresh_nested_profile(matrix: torch.Tensor, repeats: int = 5):
    samples = []
    aggregate = defaultdict(list)
    for repeat in range(repeats):
        recorder = NestedRecorder()
        recorder.install()
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        try:
            begin.record()
            output = sub.custom_kernel(matrix)
            end.record()
            end.synchronize()
        finally:
            recorder.restore()
        parent_ms = float(begin.elapsed_time(end))
        rows = recorder.result()
        samples.append(parent_ms)
        for name, row in rows.items():
            aggregate[name].append(row["sum_ms"])
        del output
        print(
            f"profile repeat={repeat + 1}/{repeats} parent={parent_ms:.6f}",
            flush=True,
        )
    return {
        "parent_median_ms": statistics.median(samples),
        "parent_samples_ms": samples,
        "nested_sum_median_ms": {
            name: statistics.median(values)
            for name, values in aggregate.items()
        },
        "nested_sum_samples_ms": dict(aggregate),
    }


def checker(matrix: torch.Tensor, output):
    result = check_implementation(matrix, output)
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {
        "checker": [bool(result[0]), str(result[1])],
        "finite": finite,
        "passed": bool(result[0] and finite),
    }


def timed_once(function):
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


@torch.no_grad()
def paired(production, candidate, pairs: int, label: str, lines: list[str]):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = timed_once(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        line = (
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} saving={saving:+.6f}"
        )
        print(line, flush=True)
        lines.append(line)
        watchdog(f"{label}_{pair_index + 1}")
    production_ms = statistics.median(samples["production"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_ms,
        "candidate_median_ms": candidate_ms,
        "independent_saving_ms": production_ms - candidate_ms,
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def isolated_newton_assets(matrix: torch.Tensor):
    captured = {}
    original = sub._e159_dense512_merge

    def wrapper(*args, **kwargs):
        output = original(*args, **kwargs)
        captured["vectors"] = output[0].detach().clone()
        return output

    sub._e159_dense512_merge = wrapper
    try:
        output = sub.custom_kernel(matrix)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e159_dense512_merge = original
    return captured["vectors"]


@torch.no_grad()
def newton(vectors: torch.Tensor):
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    return vectors @ gram


def median_timing(function, repeats: int = 12):
    for _ in range(2):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = [timed_once(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def history_ledger():
    return {
        "E692_n160_jacobi": "closed: 6 sweeps cost ~256 ms versus ~4.34 ms leaf and only marginal parent correctness",
        "E693_drop_inner_newton": "closed: actual plus rotations fail orthogonality despite ~0.38 ms saving",
        "E754_final_CQR_ownership": "closed: raw/project/project-normalize complete-QR replacements all fail",
        "BW482_CQR_cluster_factor_solve": "closed analogue: serialized cluster factor/solve was ~1.77 ms slower per CQR192 call",
        "E611_top_only_outer_newton": "closed: orthogonality residual 0.0172 exceeds 0.0061",
        "E709_E710_E711_QR_replay": "outer active320 QR replay family already explored; CUDA half replay did not clear its gate",
        "unclosed_E777": "n160 compact-WY panel residency: retain math, collapse five global Q panel waves into one persistent CUDA wave",
    }


def render_report(result):
    stage = result["stage24"]
    parent_row = result["parent32"]
    profile = result["fresh_nested_profile"]
    nested = profile["nested_sum_median_ms"]
    return "\n".join(
        [
            "# E777 dense512 persistent n160 replay",
            "",
            f"Production SHA256: `{EXPECTED_HASH}` (unchanged). Default stream only.",
            "",
            "## Fresh current-hash profile",
            "",
            f"Instrumented parent median: {profile['parent_median_ms']:.6f} ms.",
            "",
            "| Inclusive nested phase | Median summed time (ms) |",
            "|---|---:|",
            *[
                f"| `{name}` | {value:.6f} |"
                for name, value in sorted(
                    nested.items(), key=lambda item: item[1], reverse=True
                )
            ],
            "",
            "## Candidate",
            "",
            f"The fixed n160 CUDA kernel uses two CTAs per leaf, {SHARED_BYTES} bytes "
            "of shared memory per CTA, and keeps a 160x80 Q tile resident across "
            "all five compact-WY panels.",
            "",
            f"Replay stage paired saving: {stage['paired_saving_median_ms']:+.6f} ms "
            f"({stage['production_median_ms']:.6f} -> {stage['candidate_median_ms']:.6f}).",
            "",
            f"Whole parent paired saving: {parent_row['paired_saving_median_ms']:+.6f} ms "
            f"({parent_row['production_median_ms']:.6f} -> {parent_row['candidate_median_ms']:.6f}).",
            "",
            f"Decision: **{result['decision']}**; promotion requires checker/rotations, "
            f"mask parity, and at least {GATE_MS:.2f} ms parent saving.",
            "",
        ]
    )


@torch.no_grad()
def main():
    watchdog("start")
    before = environment("start")
    lines = [f"start_hash={source_hash()}"]
    actual, declared = matrix_for()

    production_capture, assets = capture_assets(actual)
    production_check = checker(actual, production_capture)
    profile = fresh_nested_profile(actual)
    replay_vectors = assets["vectors"]
    replay_saved = assets["saved"]
    if assets["shape"] != [1280, 160, 160]:
        raise RuntimeError(f"unexpected n160 replay shape: {assets['shape']}")

    reference = ORIGINAL_REPLAY(replay_vectors.clone(), replay_saved)
    candidate_replay = persistent_replay(replay_vectors.clone(), replay_saved)
    torch.cuda.synchronize()
    replay_difference = {
        "max_abs": float((reference - candidate_replay).abs().amax().item()),
        "mean_abs": float((reference - candidate_replay).abs().mean().item()),
        "finite": bool(torch.isfinite(candidate_replay).all().item()),
    }
    stage_timing = paired(
        lambda: ORIGINAL_REPLAY(replay_vectors.clone(), replay_saved),
        lambda: persistent_replay(replay_vectors.clone(), replay_saved),
        STAGE_PAIRS,
        "replay_stage",
        lines,
    )

    actual_production, prod_inner, prod_final = captured_parent(actual, False)
    actual_candidate, cand_inner, cand_final = captured_parent(actual, True)
    actual_result = {
        "production": checker(actual, actual_production),
        "candidate": checker(actual, actual_candidate),
        "inner_mask_equal": bool(torch.equal(prod_inner, cand_inner)),
        "final_mask_equal": bool(torch.equal(prod_final, cand_final)),
        "production_inner_failed": [
            int(x) for x in torch.nonzero(prod_inner)[:, 0].cpu().tolist()
        ],
        "candidate_inner_failed": [
            int(x) for x in torch.nonzero(cand_inner)[:, 0].cpu().tolist()
        ],
        "production_final_failed": [
            int(x) for x in torch.nonzero(prod_final)[:, 0].cpu().tolist()
        ],
        "candidate_final_failed": [
            int(x) for x in torch.nonzero(cand_final)[:, 0].cpu().tolist()
        ],
    }
    print("actual", actual_result, flush=True)

    rotation_screens = []
    for rotation in ROTATIONS:
        matrix, local_declared = matrix_for(rotation)
        production_output, production_inner, production_final = captured_parent(
            matrix, False
        )
        candidate_output, candidate_inner, candidate_final = captured_parent(
            matrix, True
        )
        row = {
            "rotation": rotation,
            "declared_seed": local_declared,
            "production": checker(matrix, production_output),
            "candidate": checker(matrix, candidate_output),
            "inner_mask_equal": bool(
                torch.equal(production_inner, candidate_inner)
            ),
            "final_mask_equal": bool(
                torch.equal(production_final, candidate_final)
            ),
            "production_inner_failed": [
                int(x)
                for x in torch.nonzero(production_inner)[:, 0].cpu().tolist()
            ],
            "candidate_inner_failed": [
                int(x)
                for x in torch.nonzero(candidate_inner)[:, 0].cpu().tolist()
            ],
        }
        rotation_screens.append(row)
        print(
            f"rotation={rotation} pass={row['candidate']['passed']} "
            f"inner_equal={row['inner_mask_equal']} "
            f"final_equal={row['final_mask_equal']}",
            flush=True,
        )
        del matrix, production_output, candidate_output
        watchdog(f"rotation_{rotation}")

    screens_pass = bool(
        production_check["passed"]
        and actual_result["production"]["passed"]
        and actual_result["candidate"]["passed"]
        and actual_result["inner_mask_equal"]
        and actual_result["final_mask_equal"]
        and all(
            row["production"]["passed"]
            and row["candidate"]["passed"]
            and row["inner_mask_equal"]
            and row["final_mask_equal"]
            for row in rotation_screens
        )
    )

    parent_timing = paired(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        PARENT_PAIRS,
        "parent",
        lines,
    )
    pre_newton = isolated_newton_assets(actual)
    headroom = {
        "outer_newton": median_timing(lambda: newton(pre_newton.clone())),
        "final_finite_scan": median_timing(
            lambda: ORIGINAL_FINITE(actual_candidate[0], actual_candidate[1])
        ),
    }

    gate = bool(
        screens_pass
        and parent_timing["paired_saving_median_ms"] >= GATE_MS
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    decision = "PROMOTE" if gate else (
        "NO_GO_CORRECTNESS_OR_MASK" if not screens_pass else "NO_GO_GATE"
    )
    watchdog("finish")
    after = environment("finish")
    result = {
        "experiment": "E777 dense512 persistent n160 compact-WY replay",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "declared_seed": declared,
        "environment_before": before,
        "environment_after": after,
        "history_ledger": history_ledger(),
        "fresh_nested_profile": profile,
        "captured_replay_shape": assets["shape"],
        "candidate": {
            "kernel": NAME,
            "threads": THREADS,
            "ctas_per_leaf": 2,
            "resident_q_shape_per_cta": [N, COLS],
            "shared_bytes": SHARED_BYTES,
            "panels_consumed_per_launch": PANELS,
            "retained": [
                "n160 reduction",
                "clustered tridiagonal solve",
                "compact-WY control construction",
                "inner and outer Newton/Rayleigh/sort/finite guards",
            ],
        },
        "replay_difference": replay_difference,
        "stage24": stage_timing,
        "actual": actual_result,
        "rotation_screens": rotation_screens,
        "screens_pass": screens_pass,
        "parent32": parent_timing,
        "headroom_profile": headroom,
        "gate": {
            "required_parent_saving_ms": GATE_MS,
            "required_parent_wins": 24,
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
                "screens_pass": screens_pass,
                "replay_difference": replay_difference,
                "stage": stage_timing,
                "parent": parent_timing,
                "headroom": headroom,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
