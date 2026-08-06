"""SM100 Triton resource audit and compact-WY launch sweep.

The full resource grid is evaluated at the production 32x64 tile.  The best
resource configuration then evaluates every previously safe block tile.  All
timings include triangular formation, Q cloning, and every panel launch.
Only paired cold-L2 winners can be patched into parents in-process.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import statistics
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Iterator

import torch
import triton
from cuda.bindings import driver

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
MAXNREGS = (64, 96, 128, 168, 232, None)
WARPS = (4, 8)
STAGES = (1, 2, 3)
SAFE_TILES = ((32, 32), (32, 64), (32, 128), (64, 64), (64, 128))


@dataclass(frozen=True)
class Config:
    num_warps: int
    num_stages: int
    maxnreg: int | None
    num_ctas: int = 1
    block_rows: int = 32
    block_cols: int = 64

    @property
    def label(self) -> str:
        register = "none" if self.maxnreg is None else str(self.maxnreg)
        return (
            f"w{self.num_warps}_s{self.num_stages}_r{register}_c{self.num_ctas}_"
            f"br{self.block_rows}_bc{self.block_cols}"
        )


def form_triangular(saved: torch.Tensor) -> torch.Tensor:
    batch, n, _ = saved.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=saved.device,
        dtype=saved.dtype,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved,
        triangular,
        n,
        panel_total,
        panel_width=panel_width,
        block_rows=32,
        num_warps=4,
        num_stages=2,
    )
    return triangular


def panel_arguments(
    q: torch.Tensor,
    saved: torch.Tensor,
    triangular: torch.Tensor,
    panel_id: int,
):
    batch, n, _ = q.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    panel_start = panel_id * panel_width
    panel_count = min(panel_width, n - 2 - panel_start)
    active_start = panel_start + 1
    panel_rows = n - active_start
    args = (
        q,
        saved,
        triangular,
        n,
        active_start,
        panel_rows,
        n * n,
        panel_start * n + active_start,
        n,
        panel_count,
        0,
        panel_total * panel_width * panel_width,
        panel_id * panel_width * panel_width,
    )
    grid = (batch, triton.cdiv(n, 64))
    return args, grid


def launch_options(config: Config) -> dict[str, object]:
    options: dict[str, object] = {
        "panel_width": 32,
        "masked_support": True,
        "projection_stages": config.num_stages,
        "block_rows": config.block_rows,
        "block_cols": config.block_cols,
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "num_ctas": config.num_ctas,
    }
    if config.maxnreg is not None:
        options["maxnreg"] = config.maxnreg
    return options


def compile_representative(
    q: torch.Tensor,
    saved: torch.Tensor,
    triangular: torch.Tensor,
    config: Config,
):
    # Panel zero has the longest support and representative runtime alignment.
    args, _ = panel_arguments(q, saved, triangular, 0)
    grid = (q.shape[0], triton.cdiv(q.shape[-1], config.block_cols))
    return sub._compact_wy_backtransform_kernel.warmup(
        *args, grid=grid, **launch_options(config)
    )


def replay_config(
    vectors: torch.Tensor,
    saved: torch.Tensor,
    config: Config,
) -> torch.Tensor:
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = (n - 2 + panel_width - 1) // panel_width
    triangular = form_triangular(saved)
    for panel_id in range(panel_total - 1, -1, -1):
        args, _ = panel_arguments(vectors, saved, triangular, panel_id)
        grid = (batch, triton.cdiv(n, config.block_cols))
        sub._compact_wy_backtransform_kernel[grid](
            *args, **launch_options(config)
        )
    return vectors


def instruction_counts(ptx: str) -> dict[str, int]:
    names = (
        "tcgen05.alloc",
        "tcgen05.mma",
        "tcgen05.commit",
        "tcgen05.ld",
        "tcgen05.dealloc",
        "wgmma",
        "mma.sync",
        "ldmatrix",
        "cp.async",
        "barrier.cluster",
        "mapa.shared",
    )
    return {name: ptx.count(name) for name in names}


def virtual_registers(ptx: str) -> dict[str, int]:
    result = {}
    for kind, prefix in (("pred", "%p"), ("b16", "%rs"), ("b32", "%r"), ("b64", "%rd")):
        match = re.search(
            rf"\.reg\s+\.{kind}\s+{re.escape(prefix)}<(\d+)>;", ptx
        )
        result[kind] = int(match.group(1)) if match else 0
    return result


def function_attribute(compiled, attribute) -> int | None:
    try:
        compiled._init_handles()
        error, value = driver.cuFuncGetAttribute(attribute, compiled.function)
        if int(error) != 0:
            return None
        return int(value)
    except Exception:
        return None


def resource_audit(compiled) -> dict[str, object]:
    metadata = compiled.metadata
    ptx = compiled.asm.get("ptx", "")
    ttgir = compiled.asm.get("ttgir", "")
    return {
        "arch": metadata.arch,
        "num_warps": metadata.num_warps,
        "num_stages": metadata.num_stages,
        "num_ctas": metadata.num_ctas,
        "requested_maxnreg": metadata.maxnreg,
        "shared_bytes": metadata.shared,
        "tmem_size": metadata.tmem_size,
        "global_scratch_bytes": metadata.global_scratch_size,
        "physical_registers_per_thread": function_attribute(
            compiled, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NUM_REGS
        ),
        "local_bytes_per_thread": function_attribute(
            compiled, driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
        ),
        "max_threads_per_block": function_attribute(
            compiled,
            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        ),
        "ptx_bytes": len(ptx),
        "virtual_register_declarations": virtual_registers(ptx),
        "instruction_counts": instruction_counts(ptx),
        "ttgir_tcgen05_mentions": ttgir.count("tcgen05"),
        "ttgir_tmem_mentions": ttgir.lower().count("tmem"),
    }


def timed(call: Callable[[], object], repeats: int) -> tuple[float, list[float], object]:
    call()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = call()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def paired(
    baseline: Callable[[], object],
    candidate: Callable[[], object],
    pairs: int,
) -> dict[str, object]:
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    output = None
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = baseline() if name == "production" else candidate()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    # The final AB/BA slot can be production; retain an explicit candidate
    # output for numerical validation without including this call in timing.
    output = candidate()
    torch.cuda.synchronize()
    return {
        "samples_ms": samples,
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "median_delta_ms": candidate_time - production,
        "output": output,
    }


def capture_replays(data: torch.Tensor):
    original = sub._tensor_wy_backtransform_saved_
    captures = []

    def wrapper(vectors: torch.Tensor, saved: torch.Tensor):
        if vectors.shape[-1] in (256, 320):
            captures.append(
                {
                    "vectors": vectors.clone(),
                    "saved": saved.clone(),
                    "shape": list(vectors.shape),
                }
            )
        return original(vectors, saved)

    sub._tensor_wy_backtransform_saved_ = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._tensor_wy_backtransform_saved_ = original
    return output, captures


def evaluate_config(
    raw: torch.Tensor,
    saved: torch.Tensor,
    reference: torch.Tensor,
    baseline_ms: float,
    config: Config,
    repeats: int,
) -> dict[str, object]:
    record: dict[str, object] = {"config": asdict(config), "label": config.label}
    try:
        triangular = form_triangular(saved)
        compiled = compile_representative(raw.clone(), saved, triangular, config)
        record["resources"] = resource_audit(compiled)
        median, samples, output = timed(
            lambda: replay_config(raw.clone(), saved, config), repeats
        )
        difference = (output - reference).abs()
        record.update(
            {
                "status": "ok",
                "median_ms": median,
                "samples_ms": samples,
                "speedup_vs_baseline": baseline_ms / median,
                "max_abs_diff": float(difference.max().item()),
                "mean_abs_diff": float(difference.mean().item()),
                "finite": bool(torch.isfinite(output).all().item()),
            }
        )
    except Exception as error:
        record.update(
            {
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
            }
        )
    print(record, flush=True)
    return record


def scan_capture(capture: dict[str, object], repeats: int, paired_pairs: int):
    raw = capture["vectors"]
    saved = capture["saved"]
    reference = sub._tensor_wy_backtransform_saved_(raw.clone(), saved)
    baseline_ms, baseline_samples, _ = timed(
        lambda: sub._tensor_wy_backtransform_saved_(raw.clone(), saved),
        max(5, repeats),
    )
    production = Config(
        num_warps=4,
        num_stages=1,
        maxnreg=None,
        num_ctas=1,
        block_rows=32,
        block_cols=64,
    )
    production_compiled = compile_representative(
        raw.clone(), saved, form_triangular(saved), production
    )
    result: dict[str, object] = {
        "shape": capture["shape"],
        "n": int(raw.shape[-1]),
        "baseline_ms": baseline_ms,
        "baseline_samples_ms": baseline_samples,
        "production_resource_audit": resource_audit(production_compiled),
    }

    # CTA-pair preflight.  IEEE dot currently lowers without TMEM; avoid
    # compiling the remaining 35 CTA-pair resource combinations if Triton
    # neither emits cluster cooperation nor improves the complete replay.
    cta2_preflight = evaluate_config(
        raw,
        saved,
        reference,
        baseline_ms,
        Config(4, 1, None, num_ctas=2),
        repeats,
    )
    result["cta2_preflight"] = cta2_preflight
    cta2_counts = cta2_preflight.get("resources", {}).get(
        "instruction_counts", {}
    )
    cta2_cooperative = (
        cta2_preflight.get("status") == "ok"
        and (
            int(cta2_counts.get("tcgen05.mma", 0)) > 0
            or int(cta2_counts.get("barrier.cluster", 0)) > 0
            or int(cta2_counts.get("mapa.shared", 0)) > 0
            or float(cta2_preflight.get("speedup_vs_baseline", 0.0)) > 1.0
        )
    )
    result["cta2_full_scan_enabled"] = cta2_cooperative

    resource_records = []
    cta_values = (1, 2) if cta2_cooperative else (1,)
    for num_ctas in cta_values:
        for warps in WARPS:
            for stages in STAGES:
                for maxnreg in MAXNREGS:
                    config = Config(
                        warps, stages, maxnreg, num_ctas=num_ctas
                    )
                    if config.label == cta2_preflight["label"]:
                        resource_records.append(cta2_preflight)
                        continue
                    resource_records.append(
                        evaluate_config(
                            raw,
                            saved,
                            reference,
                            baseline_ms,
                            config,
                            repeats,
                        )
                    )
    result["resource_scan"] = resource_records
    valid_resource = [
        row
        for row in resource_records
        if row["status"] == "ok"
        and bool(row["finite"])
        and float(row["max_abs_diff"]) <= 1.0e-5
    ]
    if not valid_resource:
        result["decision"] = "no valid resource configuration"
        return result
    best_resource = max(
        valid_resource, key=lambda row: float(row["speedup_vs_baseline"])
    )
    best = Config(**best_resource["config"])
    result["best_resource"] = best_resource["label"]

    tile_records = []
    for block_rows, block_cols in SAFE_TILES:
        config = Config(
            best.num_warps,
            best.num_stages,
            best.maxnreg,
            num_ctas=best.num_ctas,
            block_rows=block_rows,
            block_cols=block_cols,
        )
        # The production tile was already measured in the full resource grid.
        if (block_rows, block_cols) == (32, 64):
            existing = next(
                row for row in resource_records if row["label"] == config.label
            )
            tile_records.append(existing)
        else:
            tile_records.append(
                evaluate_config(
                    raw, saved, reference, baseline_ms, config, repeats
                )
            )
    result["tile_scan"] = tile_records

    candidates = [
        row
        for row in resource_records + tile_records
        if row["status"] == "ok"
        and bool(row["finite"])
        and float(row["max_abs_diff"]) <= 1.0e-5
    ]
    unique = {}
    for row in candidates:
        unique[row["label"]] = row
    top = sorted(
        unique.values(),
        key=lambda row: float(row["speedup_vs_baseline"]),
        reverse=True,
    )[:5]
    paired_records = []
    for row in top:
        config = Config(**row["config"])
        timing = paired(
            lambda: sub._tensor_wy_backtransform_saved_(raw.clone(), saved),
            lambda config=config: replay_config(raw.clone(), saved, config),
            paired_pairs,
        )
        output = timing.pop("output")
        difference = (output - reference).abs()
        paired_row = {
            "label": row["label"],
            "config": row["config"],
            **timing,
            "max_abs_diff": float(difference.max().item()),
            "mean_abs_diff": float(difference.mean().item()),
        }
        paired_records.append(paired_row)
        print("paired", paired_row, flush=True)
    result["paired_top"] = paired_records
    winner = max(paired_records, key=lambda row: float(row["speedup"]))
    result["winner"] = winner
    result["decision"] = (
        "promote" if float(winner["speedup"]) >= 1.05 else "kill below 5%"
    )
    return result


@contextlib.contextmanager
def patched_dispatch(configs: dict[int, Config]) -> Iterator[None]:
    original = sub._tensor_wy_backtransform_saved_

    def replacement(vectors: torch.Tensor, saved: torch.Tensor):
        config = configs.get(vectors.shape[-1])
        if config is None:
            return original(vectors, saved)
        return replay_config(vectors, saved, config)

    sub._tensor_wy_backtransform_saved_ = replacement
    try:
        yield
    finally:
        sub._tensor_wy_backtransform_saved_ = original


def parent_call(matrix: torch.Tensor, configs: dict[int, Config] | None = None):
    if configs is None:
        return sub.custom_kernel(matrix)
    with patched_dispatch(configs):
        return sub.custom_kernel(matrix)


def parent_evaluation(configs: dict[int, Config], pairs: int):
    cases = (
        ("dense1024", 60, 1024, 2, 75342, "dense"),
        ("rankdef512", 640, 512, 0, 770003, "rankdef"),
        ("nearrank1024", 60, 1024, 0, 770005, "nearrank"),
        (
            "lapack512",
            640,
            512,
            0,
            780001,
            "lapack_dense_even_spectrum",
        ),
    )
    result = {}
    for label, batch, n, cond, declared_seed, case in cases:
        matrix = generate_input(
            batch, n, cond, benchmark_input_seed(declared_seed), case
        )
        timing = paired(
            lambda matrix=matrix: parent_call(matrix),
            lambda matrix=matrix: parent_call(matrix, configs),
            pairs,
        )
        output = timing.pop("output")
        good, message = check_implementation(matrix, output)
        result[label] = {**timing, "correct": good, "checker": message}
        print(label, result[label], flush=True)
    return result


def evaluate(repeats: int, paired_pairs: int, parent_pairs: int):
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    parent_output, captures = capture_replays(mixed)
    parent_good, parent_message = check_implementation(mixed, parent_output)
    selected = {}
    for capture in captures:
        n = int(capture["shape"][-1])
        # Retain the largest representative batch for each replay dimension.
        if n not in selected or capture["shape"][0] > selected[n]["shape"][0]:
            selected[n] = capture
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "triton_version": triton.__version__,
        "capture_parent_checker": {"correct": parent_good, "checker": parent_message},
        "capture_shapes": [capture["shape"] for capture in captures],
        "scans": {},
    }
    for n in sorted(selected):
        result["scans"][str(n)] = scan_capture(
            selected[n], repeats, paired_pairs
        )

    promoted_configs = {}
    for n_text, scan in result["scans"].items():
        if scan.get("decision") == "promote":
            promoted_configs[int(n_text)] = Config(**scan["winner"]["config"])
    result["promoted_dimensions"] = sorted(promoted_configs)
    if not promoted_configs:
        result["decision"] = (
            "kill: no n256/n320 compact-WY resource configuration reached 5%"
        )
        return result
    result["parents"] = parent_evaluation(promoted_configs, parent_pairs)
    result["decision"] = "promoted dimensions evaluated on associated parents"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--paired-pairs", type=int, default=8)
    parser.add_argument("--parent-pairs", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw416_triton_sm100_resource_sweep.json",
    )
    args = parser.parse_args()
    result = evaluate(args.repeats, args.paired_pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
