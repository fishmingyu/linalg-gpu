"""E1010b: n160 B2 natural-2N CTA screen against production T384.

The frozen E1009 module is loaded explicitly from /tmp.  Candidate T320 and
T352 kernels change only reducer launch geometry; the production tridiagonal
solve and compact-WY replay remain byte-for-byte identical.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXPECTED = "c7ba2c2c1d917067267e2ce7336728cd4dcb73c3d00b703f8887796f547bde53"
FROZEN = Path("/tmp/e1010b_c7ba2c2c/submission.py")
OUTPUT = ROOT / "results/e1010b_n160_natural_2n_threads_c7ba2c2c.json"
LOG = ROOT / "results/e1010b_n160_natural_2n_threads_c7ba2c2c.log"
# T320 is the natural 2N mapping; T352 is the requested one-warp control.
CONFIGS = (320, 352)
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_GATE_MS = 0.05
PARENT_TARGET_MS = 0.10


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(FROZEN) != EXPECTED:
    raise RuntimeError(f"frozen source drift: {digest(FROZEN)}")
spec = importlib.util.spec_from_file_location("e1010b_frozen_submission", FROZEN)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load {FROZEN}")
sub = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sub
spec.loader.exec_module(sub)
if Path(sub.__file__).resolve() != FROZEN.resolve():
    raise RuntimeError(f"unexpected module path: {sub.__file__}")

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_LEAF = sub._e107_eigh160


def workspace_digest() -> str:
    return digest(ROOT / "submission.py")


def environment(stage: str) -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    return {
        "stage": stage,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": props.name,
        "device_uuid": str(props.uuid),
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "workspace_sha256": workspace_digest(),
        "frozen_sha256": digest(FROZEN),
        "loaded_source": str(Path(sub.__file__).resolve()),
    }


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def shared_bytes() -> int:
    n = 160
    panel = 2
    return (
        n * (n + 1) // 2
        + 2 * panel * n
        + n
        + 32
        + 2 * panel
    ) * 4


@functools.cache
def reduce_kernel(threads: int):
    if threads not in CONFIGS:
        raise ValueError(threads)
    warps = threads // 32
    update_rows = threads // 16
    name = f"e1010b_reduce160_b2_t{threads}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    anchors = {
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;": 1,
        sub._E185_N176_BLOCK4_REDUCE_NAME: 1,
        "__launch_bounds__(768,1)": 1,
        "total=tid<24?scratch[tid]:0.f": 2,
        "constexpr int G=4;": 1,
        "constexpr int PAIRS=16,ROWS=48;": 1,
    }
    for anchor, expected in anchors.items():
        observed = source.count(anchor)
        if observed != expected:
            raise RuntimeError(
                f"source anchor drift {anchor!r}: {observed} != {expected}"
            )
    source = (
        source.replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=160,TRI=N*(N+1)/2,B=2;",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace(
            "__launch_bounds__(768,1)",
            f"__launch_bounds__({threads},1)",
        )
        .replace(
            "total=tid<24?scratch[tid]:0.f",
            f"total=tid<{warps}?scratch[tid]:0.f",
        )
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS=16,ROWS={update_rows};",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def candidate_leaf(data: torch.Tensor, *, threads: int):
    """Candidate reducer followed by unchanged production solve/replay."""
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    reduce_kernel(threads).launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=shared_bytes(),
    )
    sub._e107_solve160_kernel().launch(
        (batch * 2, 1, 1),
        (384, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=56 * 1024,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(threads: int | None):
    if threads is None:
        sub._e107_eigh160 = ORIGINAL_LEAF
    else:
        sub._e107_eigh160 = functools.partial(
            candidate_leaf, threads=threads
        )
    try:
        yield
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF


@torch.no_grad()
def parent(data: torch.Tensor, threads: int | None):
    with patched(threads):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_leaf(data: torch.Tensor):
    holder = []

    def wrapper(leaves: torch.Tensor):
        holder.append(leaves.detach().clone())
        return ORIGINAL_LEAF(leaves)

    sub._e107_eigh160 = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF
    if len(holder) != 1:
        raise RuntimeError(f"expected one n160 leaf call, observed {len(holder)}")
    return holder[0], output


class ReduceRunner:
    def __init__(self, data: torch.Tensor, threads: int | None):
        self.data = data
        self.saved = torch.empty_like(data)
        self.diagonal = torch.empty(data.shape[:-1], device=data.device)
        self.off_diagonal = torch.empty_like(self.diagonal)
        self.timers = torch.empty(
            (data.shape[0], 5), device=data.device, dtype=torch.int64
        )
        if threads is None:
            self.kernel = sub._e1008_reduce160_block2_kernel()
            self.threads = 384
        else:
            self.kernel = reduce_kernel(threads)
            self.threads = threads

    def __call__(self):
        self.kernel.launch(
            (self.data.shape[0], 1, 1),
            (self.threads, 1, 1),
            (
                self.data,
                self.saved,
                self.diagonal,
                self.off_diagonal,
                self.timers,
            ),
            shared_mem=shared_bytes(),
        )


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(baseline, candidate, pairs: int) -> dict:
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


def stage_timing(data: torch.Tensor, threads: int) -> dict:
    return paired(
        ReduceRunner(data, None), ReduceRunner(data, threads), 14
    )


def check_output(data, output) -> dict:
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


@torch.no_grad()
def audit_parent(data: torch.Tensor, threads: int | None):
    original = torch.linalg.eigh
    fallbacks = []

    def traced(matrix, *args, **kwargs):
        if (
            isinstance(matrix, torch.Tensor)
            and matrix.ndim == 3
            and matrix.shape[-1] >= 512
        ):
            fallbacks.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = parent(data, threads)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    checked = check_output(data, output)
    del output
    return {**checked, "fallbacks": fallbacks}


def validate(threads: int) -> list[dict]:
    records = []
    for rotation in (None, *ROTATIONS):
        data = matrix_for(rotation)
        production = audit_parent(data, None)
        candidate = audit_parent(data, threads)
        records.append(
            {
                "rotation": rotation,
                "shape": list(data.shape),
                "production": production,
                "candidate": candidate,
                "fallback_parity": (
                    production["fallbacks"] == candidate["fallbacks"]
                ),
                "checker_parity": bool(
                    production["checker"][0] == candidate["checker"][0]
                ),
            }
        )
        print(
            f"rotation={rotation} check="
            f"{production['checker'][0]}->{candidate['checker'][0]} "
            f"fallbacks={production['fallbacks']}->{candidate['fallbacks']}",
            flush=True,
        )
        del data
    return records


@torch.no_grad()
def main() -> None:
    start = environment("start")
    if start["workspace_sha256"] != EXPECTED:
        raise RuntimeError(
            f"workspace source drift at start: {start['workspace_sha256']}"
        )
    if start["current_stream"] != start["default_stream"]:
        raise RuntimeError("E1010b must run on the default CUDA stream")

    data = matrix_for()
    leaves, warm_output = capture_leaf(data)
    warm_check = check_output(data, warm_output)
    del warm_output
    if list(leaves.shape) != [1280, 160, 160]:
        raise RuntimeError(f"unexpected leaf shape: {tuple(leaves.shape)}")
    print(
        f"captured leaves={tuple(leaves.shape)} warm={warm_check}",
        flush=True,
    )

    result = {
        "experiment": "E1010b n160 B2 natural-2N thread screen",
        "source_sha256": EXPECTED,
        "frozen_source": str(FROZEN),
        "environment_start": start,
        "baseline": {
            "panel": 2,
            "threads": 384,
            "matvec_group": 2,
            "warps": 12,
            "update_rows": 24,
        },
        "stage_gate_ms": STAGE_GATE_MS,
        "parent_target_ms": PARENT_TARGET_MS,
        "leaf_shape": list(leaves.shape),
        "warm_check": warm_check,
        "configs": {},
    }

    parent_survivors = []
    for threads in CONFIGS:
        name = f"b2_t{threads}"
        reduce_kernel(threads)
        stage = stage_timing(leaves, threads)
        direct_output = candidate_leaf(leaves, threads=threads)
        direct_check = check_output(leaves, direct_output)
        del direct_output
        stage_pass = bool(
            stage["paired_saving_median_ms"] >= STAGE_GATE_MS
            and direct_check["finite"]
        )
        row = {
            "panel": 2,
            "threads": threads,
            "matvec_group": 2,
            "warps": threads // 32,
            "update_rows": threads // 16,
            "stage": stage,
            "direct_check": direct_check,
            "stage_pass": stage_pass,
            "actual": None,
            "parent": None,
        }
        print(
            f"stage {name} saving="
            f"{stage['paired_saving_median_ms']:+.6f}ms "
            f"wins={stage['wins']}/{stage['pairs']} pass={stage_pass}",
            flush=True,
        )
        if stage_pass:
            production_actual = audit_parent(data, None)
            candidate_actual = audit_parent(data, threads)
            actual_safe = bool(
                production_actual["checker"][0]
                and candidate_actual["checker"][0]
                and candidate_actual["finite"]
                and production_actual["fallbacks"]
                == candidate_actual["fallbacks"]
            )
            row["actual"] = {
                "production": production_actual,
                "candidate": candidate_actual,
                "fallback_parity": (
                    production_actual["fallbacks"]
                    == candidate_actual["fallbacks"]
                ),
            }
            if actual_safe:
                row["parent"] = paired(
                    lambda: parent(data, None),
                    lambda threads=threads: parent(data, threads),
                    40,
                )
                if row["parent"]["paired_saving_median_ms"] > 0:
                    parent_survivors.append(name)
                print(
                    f"parent {name} saving="
                    f"{row['parent']['paired_saving_median_ms']:+.6f}ms "
                    f"wins={row['parent']['wins']}/{row['parent']['pairs']}",
                    flush=True,
                )
        result["configs"][name] = row

    winner = max(
        parent_survivors,
        key=lambda name: result["configs"][name]["parent"][
            "paired_saving_median_ms"
        ],
        default=None,
    )
    validations = []
    if winner is not None:
        validations = validate(result["configs"][winner]["threads"])
    validation_safe = bool(
        len(validations) == 5
        and all(
            row["production"]["checker"][0]
            and row["candidate"]["checker"][0]
            and row["candidate"]["finite"]
            and row["fallback_parity"]
            and row["checker_parity"]
            for row in validations
        )
    )
    target_met = bool(
        winner is not None
        and result["configs"][winner]["parent"][
            "paired_saving_median_ms"
        ] >= PARENT_TARGET_MS
        and result["configs"][winner]["parent"]["wins"] >= 28
    )
    result["winner"] = winner
    result["validations"] = validations
    result["target_met"] = target_met
    result["decision"] = (
        "PROMOTE" if target_met and validation_safe else "NO_GO"
    )
    finish = environment("finish")
    result["environment_finish"] = finish
    if finish["workspace_sha256"] != start["workspace_sha256"]:
        raise RuntimeError(
            "workspace submission.py changed during E1010b: "
            f"{start['workspace_sha256']} -> {finish['workspace_sha256']}"
        )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        "winner": winner,
        "target_met": target_met,
        "decision": result["decision"],
        "stage_survivors": [
            name for name, row in result["configs"].items()
            if row["stage_pass"]
        ],
        "validation_count": len(validations),
        "workspace_sha256_at_finish": finish["workspace_sha256"],
    }
    LOG.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
