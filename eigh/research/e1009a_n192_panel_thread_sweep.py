"""E1009a: source-locked n192 reducer panel/thread sweep on GPU1.

Only the blocked Householder reducer is varied.  The production tridiagonal
solve and compact-WY replay are called unchanged.  Both production parents
that consume this leaf are screened: nearrank1024 and mixed512's lowrank
subgroup.  The active workspace source is monitored, but the module under
test is loaded explicitly from the /tmp freeze.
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

EXPECTED = "c47c85b82e31ea63d444f06d70046504d70320dd0d09fa1137912f7f65f59706"
FROZEN = Path("/tmp/e1009a_c47c85b8/submission.py")
OUTPUT = ROOT / "results/e1009a_n192_panel_thread_sweep_c47c85b8.json"
LOG = ROOT / "results/e1009a_n192_panel_thread_sweep_c47c85b8.log"
# Bounded first screen requested by the root experiment owner.  B3/B4 and
# wider CTAs are only justified if one of these lower-panel candidates clears
# the stage gate on both production batch regimes.
CONFIGS = ((2, 384), (2, 512))
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_GATE_MS = 0.15
PARENT_GATE_MS = 0.25


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(FROZEN) != EXPECTED:
    raise RuntimeError(f"frozen source drift: {digest(FROZEN)}")
spec = importlib.util.spec_from_file_location("e1009a_frozen_submission", FROZEN)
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


ORIGINAL_REDUCE_FACTORY = sub._e842_reduce192_kernel
ORIGINAL_DIRECT_LEAF = sub._e842_direct_n192_eigh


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


def nearrank_data(rotation: int | None = None) -> torch.Tensor:
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


def mixed_lowrank_data(rotation: int | None = None) -> torch.Tensor:
    declared = 770001 if rotation is None else _combine(770001, rotation)
    full = generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )
    mask = sub.mixed_profile_masks(full)["lowrank"]
    result = full[mask].contiguous()
    del full, mask
    return result


def shared_bytes(panel: int) -> int:
    n = 192
    triangle = n * (n + 1) // 2
    return (triangle + 2 * panel * n + n + 32 + 2 * panel) * 4


@functools.cache
def reduce_kernel(panel: int, threads: int):
    if panel not in (2, 3, 4) or threads not in (384, 512, 640, 768):
        raise ValueError((panel, threads))
    # G=4 needs at least 192 participating rows.  T640 therefore retains
    # G=2; using the n160 rule (G=4 at T640) would silently omit 32 rows.
    group = 4 if threads == 768 else 2
    warps = threads // 32
    update_rows = threads // 16
    name = f"e1009a_reduce192_b{panel}_t{threads}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    anchors = {
        "constexpr int N=176,TRI=N*(N+1)/2,B=4;": 1,
        sub._E185_N176_BLOCK4_REDUCE_NAME: 1,
        "__launch_bounds__(768,1)": 1,
        "total=tid<24?scratch[tid]:0.f": 2,
        "constexpr int G=4;": 1,
        "constexpr int PAIRS=16,ROWS=48;": 1,
    }
    for anchor, count in anchors.items():
        if source.count(anchor) != count:
            raise RuntimeError(
                f"reducer anchor drift for {anchor!r}: "
                f"expected {count}, found {source.count(anchor)}"
            )
    source = (
        source.replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=192,TRI=N*(N+1)/2,B={panel};",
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
        .replace("constexpr int G=4;", f"constexpr int G={group};")
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS=16,ROWS={update_rows};",
        )
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(config: tuple[int, int] | None):
    if config is None:
        sub._e842_direct_n192_eigh = ORIGINAL_DIRECT_LEAF
    else:
        sub._e842_direct_n192_eigh = functools.partial(
            candidate_direct_leaf, config=config
        )
    try:
        yield
    finally:
        sub._e842_direct_n192_eigh = ORIGINAL_DIRECT_LEAF


@torch.no_grad()
def candidate_direct_leaf(
    matrix: torch.Tensor, *, config: tuple[int, int]
):
    """Swap only reducer geometry; preserve production solve and WY replay."""
    panel, threads = config
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty(matrix.shape[:-1], device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    timers = torch.empty(
        (batch, 5), device=matrix.device, dtype=torch.int64
    )
    reduce_kernel(panel, threads).launch(
        (batch, 1, 1),
        (threads, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=shared_bytes(panel),
    )
    sub._e842_solve192_kernel().launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E842_SOLVE192_SHARED,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@torch.no_grad()
def nearrank_parent(data: torch.Tensor, config: tuple[int, int] | None):
    with patched(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def mixed_lowrank_parent(
    data: torch.Tensor, config: tuple[int, int] | None
):
    with patched(config):
        return sub._e212_mixed_lowrank512(data)


@torch.no_grad()
def direct_leaf(data: torch.Tensor, config: tuple[int, int] | None):
    with patched(config):
        return sub._e842_direct_n192_eigh(data)


@torch.no_grad()
def capture_leaf(function) -> tuple[torch.Tensor, tuple]:
    captured = []
    original = sub._e842_direct_n192_eigh

    def wrapper(matrix: torch.Tensor):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub._e842_direct_n192_eigh = wrapper
    try:
        output = function()
    finally:
        sub._e842_direct_n192_eigh = original
    if len(captured) != 1:
        raise RuntimeError(f"expected one n192 leaf call, observed {len(captured)}")
    return captured[0], output


class ReduceRunner:
    def __init__(self, data: torch.Tensor, config: tuple[int, int] | None):
        self.data = data
        self.saved = torch.empty_like(data)
        self.diagonal = torch.empty(data.shape[:-1], device=data.device)
        self.off_diagonal = torch.empty_like(self.diagonal)
        self.timers = torch.empty(
            (data.shape[0], 5), device=data.device, dtype=torch.int64
        )
        if config is None:
            self.kernel = ORIGINAL_REDUCE_FACTORY()
            self.panel = 4
            self.threads = 768
            self.shared = sub._E842_REDUCE192_SHARED
        else:
            self.panel, self.threads = config
            self.kernel = reduce_kernel(*config)
            self.shared = shared_bytes(self.panel)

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
            shared_mem=self.shared,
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


def stage_timing(
    data: torch.Tensor, config: tuple[int, int], pairs: int = 12
) -> dict:
    production = ReduceRunner(data, None)
    candidate = ReduceRunner(data, config)
    return paired(production, candidate, pairs)


def fallback_rows(fallbacks: list[list[int]]) -> int:
    return sum(shape[0] for shape in fallbacks)


@torch.no_grad()
def audit_parent(function, data, config, fallback_n: int) -> tuple:
    original = torch.linalg.eigh
    fallbacks = []

    def traced(matrix, *args, **kwargs):
        if (
            isinstance(matrix, torch.Tensor)
            and matrix.ndim == 3
            and matrix.shape[-1] == fallback_n
        ):
            fallbacks.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = function(data, config)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, fallbacks


def check_output(data, output) -> dict:
    checker = list(check_implementation(data, output))
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    return {"checker": checker, "finite": finite}


def audit_actual(function, data, config, fallback_n, production_fallbacks):
    output, fallbacks = audit_parent(function, data, config, fallback_n)
    check = check_output(data, output)
    del output
    production_rows = fallback_rows(production_fallbacks)
    candidate_rows = fallback_rows(fallbacks)
    return {
        **check,
        "fallbacks": fallbacks,
        "fallback_rows": candidate_rows,
        "added_fallback_rows": max(0, candidate_rows - production_rows),
    }


def validate_rotations(config: tuple[int, int]) -> list[dict]:
    records = []
    targets = (
        (
            "nearrank1024",
            nearrank_data,
            nearrank_parent,
            1024,
        ),
        (
            "mixed512_lowrank",
            mixed_lowrank_data,
            mixed_lowrank_parent,
            512,
        ),
    )
    for target, data_fn, function, fallback_n in targets:
        for rotation in (None, *ROTATIONS):
            data = data_fn(rotation)
            production_output, production_fallbacks = audit_parent(
                function, data, None, fallback_n
            )
            production_check = check_output(data, production_output)
            del production_output
            candidate = audit_actual(
                function,
                data,
                config,
                fallback_n,
                production_fallbacks,
            )
            records.append(
                {
                    "target": target,
                    "rotation": rotation,
                    "shape": list(data.shape),
                    "production": {
                        **production_check,
                        "fallbacks": production_fallbacks,
                        "fallback_rows": fallback_rows(production_fallbacks),
                    },
                    "candidate": candidate,
                }
            )
            print(
                f"rotation target={target} rotation={rotation} "
                f"check={candidate['checker'][0]} "
                f"fallback_rows={fallback_rows(production_fallbacks)}"
                f"->{candidate['fallback_rows']}",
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
        raise RuntimeError("E1009a must run on the default CUDA stream")

    near = nearrank_data()
    mixed = mixed_lowrank_data()
    # Capture before the production/candidate patching context; calling the
    # raw parent here lets the capture wrapper remain installed.
    near_leaf, near_warm = capture_leaf(lambda: sub.custom_kernel(near))
    mixed_leaf, mixed_warm = capture_leaf(
        lambda: sub._e212_mixed_lowrank512(mixed)
    )
    warm_checks = {
        "nearrank1024": check_output(near, near_warm),
        "mixed512_lowrank": check_output(mixed, mixed_warm),
    }
    del near_warm, mixed_warm
    print(
        f"captured near={tuple(near_leaf.shape)} "
        f"mixed={tuple(mixed_leaf.shape)} checks={warm_checks}",
        flush=True,
    )

    # Establish production fallback behavior once for the actual inputs.
    near_production, near_fallbacks = audit_parent(
        nearrank_parent, near, None, 1024
    )
    mixed_production, mixed_fallbacks = audit_parent(
        mixed_lowrank_parent, mixed, None, 512
    )
    production_actual = {
        "nearrank1024": {
            **check_output(near, near_production),
            "fallbacks": near_fallbacks,
            "fallback_rows": fallback_rows(near_fallbacks),
        },
        "mixed512_lowrank": {
            **check_output(mixed, mixed_production),
            "fallbacks": mixed_fallbacks,
            "fallback_rows": fallback_rows(mixed_fallbacks),
        },
    }
    del near_production, mixed_production

    result = {
        "experiment": "E1009a n192 reducer B2/B3/B4 and thread sweep",
        "source_sha256": EXPECTED,
        "frozen_source": str(FROZEN),
        "environment_start": start,
        "configs_requested": [
            {"panel": panel, "threads": threads}
            for panel, threads in CONFIGS
        ],
        "stage_gate_ms": STAGE_GATE_MS,
        "parent_gate_ms": PARENT_GATE_MS,
        "captured_shapes": {
            "nearrank1024": list(near_leaf.shape),
            "mixed512_lowrank": list(mixed_leaf.shape),
        },
        "warm_checks": warm_checks,
        "production_actual": production_actual,
        "configs": {},
    }

    parent_candidates = []
    for config in CONFIGS:
        panel, threads = config
        name = f"b{panel}_t{threads}"
        # Compile before entering either timing interval.
        reduce_kernel(*config)
        near_stage = stage_timing(near_leaf, config)
        mixed_stage = stage_timing(mixed_leaf, config)
        near_direct = direct_leaf(near_leaf, config)
        mixed_direct = direct_leaf(mixed_leaf, config)
        direct_checks = {
            "nearrank1024": check_output(near_leaf, near_direct),
            "mixed512_lowrank": check_output(mixed_leaf, mixed_direct),
        }
        del near_direct, mixed_direct
        stage_pass = bool(
            near_stage["paired_saving_median_ms"] >= STAGE_GATE_MS
            and mixed_stage["paired_saving_median_ms"] >= STAGE_GATE_MS
            and direct_checks["nearrank1024"]["checker"][0]
            and direct_checks["mixed512_lowrank"]["checker"][0]
        )
        row = {
            "panel": panel,
            "threads": threads,
            "matvec_group": 4 if threads == 768 else 2,
            "update_rows": threads // 16,
            "shared_bytes": shared_bytes(panel),
            "stage": {
                "nearrank1024": near_stage,
                "mixed512_lowrank": mixed_stage,
            },
            "direct_checks": direct_checks,
            "stage_pass": stage_pass,
            "actual": None,
            "parent": None,
        }
        print(
            f"stage {name} near="
            f"{near_stage['paired_saving_median_ms']:+.6f}ms "
            f"mixed={mixed_stage['paired_saving_median_ms']:+.6f}ms "
            f"pass={stage_pass}",
            flush=True,
        )
        if stage_pass:
            actual = {
                "nearrank1024": audit_actual(
                    nearrank_parent,
                    near,
                    config,
                    1024,
                    near_fallbacks,
                ),
                "mixed512_lowrank": audit_actual(
                    mixed_lowrank_parent,
                    mixed,
                    config,
                    512,
                    mixed_fallbacks,
                ),
            }
            actual_safe = all(
                target["checker"][0]
                and target["finite"]
                and target["added_fallback_rows"] == 0
                for target in actual.values()
            )
            row["actual"] = actual
            if actual_safe:
                row["parent"] = {
                    "nearrank1024": paired(
                        lambda: nearrank_parent(near, None),
                        lambda config=config: nearrank_parent(near, config),
                        12,
                    ),
                    "mixed512_lowrank": paired(
                        lambda: mixed_lowrank_parent(mixed, None),
                        lambda config=config: mixed_lowrank_parent(
                            mixed, config
                        ),
                        12,
                    ),
                }
                parent_pass = all(
                    timing["paired_saving_median_ms"] >= PARENT_GATE_MS
                    and timing["wins"] >= 8
                    for timing in row["parent"].values()
                )
                row["parent_pass"] = parent_pass
                if parent_pass:
                    parent_candidates.append(name)
                print(
                    f"parent {name} near="
                    f"{row['parent']['nearrank1024']['paired_saving_median_ms']:+.6f}ms "
                    f"mixed="
                    f"{row['parent']['mixed512_lowrank']['paired_saving_median_ms']:+.6f}ms "
                    f"pass={parent_pass}",
                    flush=True,
                )
            else:
                row["parent_pass"] = False
        result["configs"][name] = row

    winner = max(
        parent_candidates,
        key=lambda name: min(
            result["configs"][name]["parent"][target][
                "paired_saving_median_ms"
            ]
            for target in ("nearrank1024", "mixed512_lowrank")
        ),
        default=None,
    )
    validations = []
    if winner is not None:
        winner_row = result["configs"][winner]
        winner_config = (winner_row["panel"], winner_row["threads"])
        validations = validate_rotations(winner_config)
    validation_safe = bool(
        validations
        and len(validations) == 10
        and all(
            row["production"]["checker"][0]
            and row["candidate"]["checker"][0]
            and row["candidate"]["finite"]
            and row["candidate"]["added_fallback_rows"] == 0
            for row in validations
        )
    )
    result["winner"] = winner
    result["validations"] = validations
    result["decision"] = (
        "PROMOTE" if winner is not None and validation_safe else "NO_GO"
    )
    finish = environment("finish")
    result["environment_finish"] = finish
    if finish["workspace_sha256"] != start["workspace_sha256"]:
        raise RuntimeError(
            "workspace submission.py changed during E1009a: "
            f"{start['workspace_sha256']} -> {finish['workspace_sha256']}"
        )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    summary = {
        "winner": winner,
        "decision": result["decision"],
        "stage_survivors": [
            name for name, row in result["configs"].items()
            if row["stage_pass"]
        ],
        "parent_survivors": parent_candidates,
        "validation_count": len(validations),
        "workspace_sha256_at_finish": finish["workspace_sha256"],
    }
    LOG.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
