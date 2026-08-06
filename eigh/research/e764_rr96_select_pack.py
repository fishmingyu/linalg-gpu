"""E764 CUDA fusion for LAPACK-even rank96 select/pack preparation."""

from __future__ import annotations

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
from research import e760_lapack_rr_ownership as e760
from utils import clear_l2_cache


EXPECTED_HASH = "3350675f156a630c98212569821c9c645307b58d6191337df87d9b100b08ca9d"
RESULT_PATH = ROOT / "results/e764_rr96_select_pack.json"
LOG_PATH = ROOT / "results/e764_rr96_select_pack.log"
SYMBOL = "e764_rr96_select_pack"
ROTATIONS = e760.STANDARD_ROTATIONS
LOG_LINES: list[str] = []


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


CUDA_SOURCE = rf'''
extern "C" __global__ __launch_bounds__(512, 1)
void {SYMBOL}(
    const float* __restrict__ q,
    const float* __restrict__ projected,
    float* __restrict__ row_energy_out,
    float* __restrict__ top_values,
    long long* __restrict__ indices,
    float* __restrict__ selected,
    float* __restrict__ local,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  const int matrix = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long matrix_base = (long long)matrix * N * N;
  __shared__ float energies[N];
  __shared__ int order[N];

  // Sixteen warps reduce sixteen rows concurrently.  Explicit RN multiply
  // and add preserve FP32 square/sum semantics without approximate ranking.
  for (int wave = 0; wave < 32; ++wave) {{
    const int row = wave * 16 + warp;
    float energy = 0.0f;
    #pragma unroll
    for (int column = lane; column < N; column += 32) {{
      float value = projected[matrix_base + (long long)row * N + column];
      if (column == row) value = 0.0f;
      const float square = __fmul_rn(value, value);
      energy = __fadd_rn(energy, square);
    }}
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      energy = __fadd_rn(
          energy, __shfl_down_sync(0xffffffffu, energy, offset));
    if (lane == 0) {{
      energies[row] = energy;
      order[row] = row;
      row_energy_out[(long long)matrix * N + row] = energy;
    }}
    __syncthreads();
  }}

  // Exact full bitonic ordering of all 512 energies.  No threshold, bucket,
  // or approximate top-k is used.  Equal keys use the row index only to make
  // the otherwise unspecified tie behavior deterministic.
  for (int width = 2; width <= N; width <<= 1) {{
    for (int stride = width >> 1; stride > 0; stride >>= 1) {{
      const int peer = tid ^ stride;
      if (peer > tid) {{
        const float left_value = energies[tid];
        const float right_value = energies[peer];
        const int left_index = order[tid];
        const int right_index = order[peer];
        const bool ascending = (tid & width) == 0;
        const bool greater = (left_value > right_value)
            || (left_value == right_value && left_index > right_index);
        const bool swap = ascending ? greater : !greater;
        if (swap) {{
          energies[tid] = right_value;
          energies[peer] = left_value;
          order[tid] = right_index;
          order[peer] = left_index;
        }}
      }}
      __syncthreads();
    }}
  }}

  if (tid < R) {{
    const int source = N - 1 - tid;
    top_values[(long long)matrix * R + tid] = energies[source];
    indices[(long long)matrix * R + tid] = (long long)order[source];
  }}
  __syncthreads();

  const long long selected_base = (long long)matrix * N * R;
  for (int linear = tid; linear < N * R; linear += blockDim.x) {{
    const int row = linear / R;
    const int rank = linear - row * R;
    const int column = order[N - 1 - rank];
    selected[selected_base + linear] =
        q[matrix_base + (long long)row * N + column];
  }}
  const long long local_base = (long long)matrix * R * R;
  for (int linear = tid; linear < R * R; linear += blockDim.x) {{
    const int local_row = linear / R;
    const int local_column = linear - local_row * R;
    const int row = order[N - 1 - local_row];
    const int column = order[N - 1 - local_column];
    local[local_base + linear] =
        projected[matrix_base + (long long)row * N + column];
  }}
}}
'''


@functools.cache
def rr96_kernel():
    image = sub._fast_nvrtc_compile(CUDA_SOURCE, SYMBOL)
    return sub.CUDAKernel(image, SYMBOL)


@torch.no_grad()
def rr96_select_pack(q: torch.Tensor, projected: torch.Tensor):
    batch, n, _ = q.shape
    if n != 512 or projected.shape != q.shape:
        raise ValueError("rr96_select_pack requires paired batch x 512 x 512")
    row_energy = torch.empty((batch, 512), device=q.device, dtype=torch.float32)
    top_values = torch.empty((batch, 96), device=q.device, dtype=torch.float32)
    indices = torch.empty((batch, 96), device=q.device, dtype=torch.int64)
    selected = torch.empty((batch, 512, 96), device=q.device, dtype=torch.float32)
    local = torch.empty((batch, 96, 96), device=q.device, dtype=torch.float32)
    rr96_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (
            q,
            projected,
            row_energy,
            top_values,
            indices,
            selected,
            local,
            batch,
        ),
    )
    return row_energy, top_values, indices, selected, local


@torch.no_grad()
def production_select_pack(q: torch.Tensor, projected: torch.Tensor):
    batch, n, _ = q.shape
    values = projected.diagonal(dim1=-2, dim2=-1)
    offdiag = projected - torch.diag_embed(values)
    row_energy = offdiag.square().sum(dim=-1)
    top = row_energy.topk(96, dim=-1)
    indices = top.indices
    selected = q.gather(2, indices[:, None, :].expand(-1, n, -1))
    rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
    local = rows.gather(2, indices[:, None, :].expand(-1, 96, -1))
    return row_energy, top.values, indices, selected, local


def build_capture_manual():
    source = inspect.getsource(e760.ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e764_capture_manual(", 1
    )
    anchor = "    values = projected.diagonal(dim1=-2, dim2=-1)\n"
    if source.count(anchor) != 1:
        raise RuntimeError("capture projected anchor changed")
    source = source.replace(anchor, "    return q, projected\n" + anchor, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["e764_capture_manual"]


def build_fast(name: str, manual):
    source = inspect.getsource(e760.ORIGINAL_FAST).replace(
        "def _lapack_even_fast_solver(", f"def {name}(", 1
    )
    namespace = dict(sub.__dict__)
    namespace["lapack_even_manual"] = manual
    exec(source, namespace)
    return namespace[name]


CAPTURE_MANUAL = build_capture_manual()
CAPTURE_FAST = build_fast("e764_capture_fast", CAPTURE_MANUAL)


def build_candidate_manual():
    source = inspect.getsource(e760.ORIGINAL_MANUAL).replace(
        "def lapack_even_manual(", "def e764_candidate_manual(", 1
    )
    old = '''    values = projected.diagonal(dim1=-2, dim2=-1)
    offdiag = projected - torch.diag_embed(values)
    row_energy = offdiag.square().sum(dim=-1)
    top = row_energy.topk(repair_rank, dim=-1)
    indices = top.indices
    gather = indices[:, None, :].expand(-1, n, -1)
    selected = q.gather(2, gather)
    rows = projected.gather(1, indices[:, :, None].expand(-1, -1, n))
    local = rows.gather(
        2, indices[:, None, :].expand(-1, repair_rank, -1)
    )
'''
    new = '''    values = projected.diagonal(dim1=-2, dim2=-1)
    if repair_rank != 96:
        raise ValueError("e764 candidate owns only fixed rank96")
    row_energy, top_values, indices, selected, local = (
        e764_rr96_select_pack(q, projected)
    )
    gather = indices[:, None, :].expand(-1, n, -1)
'''
    if source.count(old) != 1:
        raise RuntimeError("candidate select-pack anchor changed")
    source = source.replace(old, new, 1)
    if source.count("top.values") != 2:
        raise RuntimeError("candidate top-values ownership changed")
    source = source.replace("top.values", "top_values")
    namespace = dict(sub.__dict__)
    namespace["e764_rr96_select_pack"] = rr96_select_pack
    exec(source, namespace)
    return namespace["e764_candidate_manual"]


CANDIDATE_MANUAL = build_candidate_manual()
CANDIDATE_FAST = build_fast("e764_candidate_fast", CANDIDATE_MANUAL)


def max_abs_rel(production: torch.Tensor, candidate: torch.Tensor) -> dict:
    difference = (production - candidate).abs()
    denominator = production.abs().clamp_min(1.0e-30)
    return {
        "max_abs": float(difference.amax().item()),
        "max_rel": float((difference / denominator).amax().item()),
        "allclose_rtol1e_5_atol1e_12": bool(
            torch.allclose(production, candidate, rtol=1.0e-5, atol=1.0e-12)
        ),
    }


def equivalence(production, candidate, q: torch.Tensor, projected: torch.Tensor) -> dict:
    p_energy, p_top, p_indices, p_selected, p_local = production
    c_energy, c_top, c_indices, c_selected, c_local = candidate
    indices_equal = bool(torch.equal(p_indices, c_indices))
    p_sets = p_indices.sort(dim=1).values
    c_sets = c_indices.sort(dim=1).values
    sets_equal = bool(torch.equal(p_sets, c_sets))
    expected_selected = q.gather(
        2, c_indices[:, None, :].expand(-1, q.shape[1], -1)
    )
    expected_rows = projected.gather(
        1, c_indices[:, :, None].expand(-1, -1, projected.shape[2])
    )
    expected_local = expected_rows.gather(
        2, c_indices[:, None, :].expand(-1, 96, -1)
    )
    expected_top = c_energy.gather(1, c_indices)
    production_top97 = p_energy.topk(97, dim=1).values
    candidate_top97 = c_energy.topk(97, dim=1).values
    production_gap = production_top97[:, 95] - production_top97[:, 96]
    candidate_gap = candidate_top97[:, 95] - candidate_top97[:, 96]
    mismatch = torch.nonzero(p_indices != c_indices, as_tuple=False)
    mismatch_rows = []
    for matrix, rank in mismatch[:16].cpu().tolist():
        production_index = int(p_indices[matrix, rank].item())
        candidate_index = int(c_indices[matrix, rank].item())
        mismatch_rows.append(
            {
                "matrix": matrix,
                "rank": rank,
                "production_index": production_index,
                "candidate_index": candidate_index,
                "production_energy_at_production_index": float(
                    p_energy[matrix, production_index].item()
                ),
                "production_energy_at_candidate_index": float(
                    p_energy[matrix, candidate_index].item()
                ),
                "candidate_energy_at_production_index": float(
                    c_energy[matrix, production_index].item()
                ),
                "candidate_energy_at_candidate_index": float(
                    c_energy[matrix, candidate_index].item()
                ),
            }
        )
    return {
        "indices_bitwise_equal": indices_equal,
        "top96_sets_equal": sets_equal,
        "different_membership_count": int((p_sets != c_sets).sum().item()),
        "different_index_count": int((p_indices != c_indices).sum().item()),
        "index_mismatches": mismatch_rows,
        "row_energy": max_abs_rel(p_energy, c_energy),
        "top_values": max_abs_rel(p_top, c_top),
        "selected_production_order_bitwise_equal": bool(
            torch.equal(p_selected, c_selected)
        ),
        "local_production_order_bitwise_equal": bool(torch.equal(p_local, c_local)),
        "selected_matches_candidate_indices_bitwise": bool(
            torch.equal(expected_selected, c_selected)
        ),
        "local_matches_candidate_indices_bitwise": bool(
            torch.equal(expected_local, c_local)
        ),
        "top_values_match_candidate_indices_bitwise": bool(
            torch.equal(expected_top, c_top)
        ),
        "boundary_96_97_gap": {
            "production_min": float(production_gap.amin().item()),
            "candidate_min": float(candidate_gap.amin().item()),
            "production_min_relative": float(
                (production_gap / production_top97[:, 95].abs().clamp_min(1e-30))
                .amin()
                .item()
            ),
            "candidate_min_relative": float(
                (candidate_gap / candidate_top97[:, 95].abs().clamp_min(1e-30))
                .amin()
                .item()
            ),
        },
        "finite": all(torch.isfinite(value).all().item() for value in candidate),
        "passed": bool(
            sets_equal
            and torch.equal(expected_selected, c_selected)
            and torch.equal(expected_local, c_local)
            and torch.equal(expected_top, c_top)
            and torch.allclose(p_energy, c_energy, rtol=1.0e-5, atol=1.0e-12)
            and torch.allclose(p_top, c_top, rtol=1.0e-5, atol=1.0e-12)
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
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        emit(
            f"{label} pair={pair + 1:02d}/{pairs} "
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


def paired_parent(data: torch.Tensor, pairs: int) -> dict:
    functions = {
        "production": lambda: e760.parent(data, e760.ORIGINAL_FAST),
        "candidate": lambda: e760.parent(data, CANDIDATE_FAST),
    }
    return paired(functions, pairs, "parent")


@torch.no_grad()
def main() -> None:
    watchdog("start")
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
        "experiment": "E764 LAPACK-even rr96 select-pack CUDA fusion",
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
        "cuda": {
            "symbol": SYMBOL,
            "symbol_occurrences": CUDA_SOURCE.count(SYMBOL),
            "grid": "one CTA per matrix",
            "block_threads": 512,
            "topk": "exact full bitonic sort of 512 row energies",
            "secondary_streams": False,
            "fallback_added": False,
        },
    }
    rr96_kernel()
    actual, declared = e760.matrix_for()
    result["declared_seed"] = declared
    q, projected = CAPTURE_FAST(actual)
    result["captured_shapes"] = {
        "q": list(q.shape),
        "projected": list(projected.shape),
    }
    production_outputs = production_select_pack(q, projected)
    candidate_outputs = rr96_select_pack(q, projected)
    result["equivalence"] = equivalence(
        production_outputs, candidate_outputs, q, projected
    )
    emit(json.dumps({"equivalence": result["equivalence"]}, sort_keys=True))
    del production_outputs, candidate_outputs
    if not result["equivalence"]["passed"]:
        result["decision"] = "NO_GO_EQUIVALENCE"
        result["submission_sha256_after"] = source_hash()
        watchdog("equivalence_failure")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        write_log()
        return

    result["stage12"] = paired(
        {
            "production": lambda: production_select_pack(q, projected),
            "candidate": lambda: rr96_select_pack(q, projected),
        },
        12,
        "stage",
    )
    stage = result["stage12"]
    if stage["median_paired_saving_ms"] < 0.45:
        result["decision"] = "NO_GO_STAGE_GATE"
        result["submission_sha256_after"] = source_hash()
        watchdog("stage_failure")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        write_log()
        return

    result["actual_plus_4"] = []
    safe = True
    actual_parent = actual
    for rotation in (None, *ROTATIONS):
        data, case_seed = e760.matrix_for(rotation)
        production = e760.audit(data, e760.ORIGINAL_FAST)
        candidate = e760.audit(data, CANDIDATE_FAST)
        parity = e760.mask_parity(production, candidate)
        row_safe = bool(
            candidate["raw"]["finite"]
            and candidate["parent"]["passed"]
            and all(parity.values())
        )
        safe &= row_safe
        result["actual_plus_4"].append(
            {
                "rotation": rotation,
                "declared_seed": case_seed,
                "production": production,
                "candidate": candidate,
                "mask_parity": parity,
                "safe": row_safe,
            }
        )
        emit(
            f"audit rotation={rotation} strict={candidate['parent']['passed']} "
            f"finite={candidate['raw']['finite']} "
            f"masks={all(parity.values())} safe={row_safe}"
        )
        if rotation is not None:
            del data
    result["actual_plus_4_safe"] = safe
    if safe:
        result["parent20"] = paired_parent(actual_parent, 20)
    else:
        result["parent20"] = None
    parent = result["parent20"]
    result["gates"] = {
        "equivalence": result["equivalence"]["passed"],
        "stage_saving_at_least_0_45_ms": (
            stage["median_paired_saving_ms"] >= 0.45
        ),
        "actual_plus_4_strict_finite_mask_parity": safe,
        "parent_saving_at_least_0_35_ms": bool(
            parent is not None and parent["median_paired_saving_ms"] >= 0.35
        ),
        "parent_wins_at_least_15_of_20": bool(
            parent is not None and parent["candidate_wins"] >= 15
        ),
    }
    result["decision"] = "GO" if all(result["gates"].values()) else "NO_GO"
    result["production_identity_restored"] = bool(
        sub._lapack_even_fast_solver is e760.ORIGINAL_FAST
        and torch.linalg.eigh is e760.ORIGINAL_EIGH
    )
    result["submission_sha256_after"] = source_hash()
    watchdog("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    emit(
        json.dumps(
            {
                "decision": result["decision"],
                "gates": result["gates"],
                "stage_saving_ms": stage["median_paired_saving_ms"],
                "parent_saving_ms": None
                if parent is None
                else parent["median_paired_saving_ms"],
                "parent_wins": None if parent is None else parent["candidate_wins"],
            },
            sort_keys=True,
        )
    )
    write_log()


if __name__ == "__main__":
    main()
