"""E743 pure-dense1024 leaf repair ablation and static steps20 fallback."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import json
import os
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e739_dense1024_steps_cqr_combo as base


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
# E739's harness helpers consult this module global dynamically.
base.EXPECTED_HASH = EXPECTED_HASH
RESULT_PATH = ROOT / "results/e743_dense1024_leaf_repair_steps20.json"
ORIGINAL_E507 = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_DENSE = sub._dense_1024_specialized
ORIGINAL_FINISH = sub._asymmetric_split_finish


MODE_SPECS = {
    # The E739 final-low-CQR -> normalize route is common to all candidates.
    # A is its safe steps22 leaf change; B is the new adjacent-MGS ablation.
    "A_steps22": {"steps": 22, "repair": True},
    "B_skip_repair": {"steps": 26, "repair": False},
    "AB_steps22_skip_repair": {"steps": 22, "repair": False},
    "steps20": {"steps": 20, "repair": True},
}


@functools.cache
def solve_kernel(steps: int):
    if steps == 26:
        return sub._e208_solve256_kernel()
    if steps == 22:
        return base.solve_kernel(22)
    if steps != 20:
        raise ValueError(steps)
    name = "e743_dense1024_twisted256_s20"
    source = sub._e208_solve256_source()
    if source.count(sub._E208_SOLVE256_NAME) != 1:
        raise RuntimeError("E208 solve symbol anchor changed")
    if source.count("step < 26") != 1:
        raise RuntimeError("E208 step anchor changed")
    source = source.replace(sub._E208_SOLVE256_NAME, name, 1).replace(
        "step < 26", "step < 20", 1
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def make_leaf(*, steps: int, repair: bool):
    @torch.no_grad()
    def leaf(leaves: torch.Tensor):
        batch = leaves.shape[0]
        saved = torch.empty_like(leaves)
        diagonal = torch.empty((batch, 256), device=leaves.device)
        off_diagonal = torch.empty_like(diagonal)
        timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
        sub._e208_reduce256_kernel().launch(
            (batch, 1, 1),
            (1024, 1, 1),
            (leaves, saved, diagonal, off_diagonal, timers),
            shared_mem=sub._E208_REDUCE256_SHARED_BYTES,
        )
        vectors = torch.empty_like(leaves)
        values = torch.empty_like(diagonal)
        workspace = torch.empty_like(leaves)
        solve_kernel(steps).launch(
            (batch, 1, 1),
            (256, 1, 1),
            (diagonal, off_diagonal, vectors, values, workspace),
        )
        if repair:
            vectors = sub.repair_twisted256_adjacent(
                vectors, values, gap_threshold=1.0e-4
            )
        vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
        return values, vectors

    leaf.__name__ = f"e743_leaf_s{steps}_{'repair' if repair else 'raw'}"
    return leaf


LEAVES = {name: make_leaf(**spec) for name, spec in MODE_SPECS.items()}


@contextmanager
def patched(mode: str, calls: dict | None = None):
    if mode == "production":
        yield
        return
    candidate_leaf = LEAVES[mode]
    if calls is None:
        calls = {"activated": [], "passthrough": [], "leaf": []}

    def counted_leaf(leaves: torch.Tensor):
        calls["leaf"].append(list(leaves.shape))
        return candidate_leaf(leaves)

    def route_local_dense(data: torch.Tensor, **kwargs):
        leaf_fn = kwargs.get("leaf_eigh_fn")
        activate = leaf_fn is counted_leaf
        key = "activated" if activate else "passthrough"
        calls[key].append(
            {
                "shape": list(data.shape),
                "child_complete_qr": bool(
                    kwargs.get("child_complete_qr", False)
                ),
            }
        )
        if not activate:
            return ORIGINAL_DENSE(data, **kwargs)
        sub._asymmetric_split_finish = base.CHILD_FINISH
        try:
            return ORIGINAL_DENSE(data, **kwargs)
        finally:
            sub._asymmetric_split_finish = ORIGINAL_FINISH

    sub._e507_dense1024_leaf_eigh_skip_newton = counted_leaf
    sub._dense_1024_specialized = route_local_dense
    try:
        yield
    finally:
        sub._dense_1024_specialized = ORIGINAL_DENSE
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
        sub._asymmetric_split_finish = ORIGINAL_FINISH


def masks_equal(production: dict, candidate: dict) -> bool:
    return base.masks_equal(production, candidate)


@torch.no_grad()
def screen_mode(
    mode: str,
    actual: torch.Tensor,
    production_rows: dict,
) -> tuple[dict, bool]:
    rows = {}
    safe = True
    for rotation in (None, *base.ROTATIONS):
        label = "actual" if rotation is None else f"rotation_{rotation}"
        data = actual if rotation is None else base.matrix_for(rotation)
        candidate = base.audited_parent(data, mode)
        production = production_rows[label]
        parity = masks_equal(production, candidate)
        row_safe = candidate["strict"] and candidate["finite"] and parity
        rows[label] = {
            "audit": candidate,
            "certificate_masks_equal": parity,
            "safe": row_safe,
        }
        safe &= bool(row_safe)
        print(
            f"{mode} {label} strict={candidate['strict']} "
            f"finite={candidate['finite']} masks_equal={parity} "
            f"repair={candidate['certificate_repair_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data
    return rows, safe


@torch.no_grad()
def main() -> None:
    base.assert_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    props = torch.cuda.get_device_properties(device)
    foreign = base.foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    # Reuse E739's audit/timing/isolation harness, but replace its route-local
    # patcher with this experiment's A/B/combination implementation.
    original_base_patched = base.patched
    base.patched = patched
    try:
        result = {
            "experiment": "E743 pure dense1024 leaf repair ablation / steps20",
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
            "static_analysis": {
                "leaf_final_newton": "already disabled by E507 final_newton=False",
                "independent_orthogonalization_block": (
                    "repair_twisted256_adjacent ordered adjacent MGS"
                ),
                "retained_required_transform": (
                    "_tensor_wy_backtransform_saved_ Householder replay"
                ),
                "dynamic_host_sync_added": False,
            },
            "mode_specs": MODE_SPECS,
            "common_candidate_change": (
                "pure route-local child n512/r256 final low CQR -> normalize"
            ),
            "retained": [
                "outer full1024 Newton",
                "outer full1024 Rayleigh values",
                "outer certificate",
                "mixed1024 and dense2048 routes",
            ],
            "screens": {},
        }
        actual = base.matrix_for()
        leaves = base.capture_leaves(actual)
        result["captured_leaf_shape"] = list(leaves.shape)

        # Static whole-batch schedules only; compile before correctness/timing.
        solve_kernel(22)
        solve_kernel(20)

        production_rows = {}
        for rotation in (None, *base.ROTATIONS):
            label = "actual" if rotation is None else f"rotation_{rotation}"
            data = actual if rotation is None else base.matrix_for(rotation)
            production_rows[label] = base.audited_parent(data, "production")
            if rotation is not None:
                del data
        result["screens"]["production"] = production_rows

        safety = {}
        for mode in ("A_steps22", "B_skip_repair", "AB_steps22_skip_repair"):
            rows, safe = screen_mode(mode, actual, production_rows)
            result["screens"][mode] = rows
            safety[mode] = safe

        repair_ablation_suitable = bool(
            safety["B_skip_repair"] and safety["AB_steps22_skip_repair"]
        )
        result["repair_ablation_suitable"] = repair_ablation_suitable
        if repair_ablation_suitable:
            selected = "AB_steps22_skip_repair"
        else:
            rows, safe = screen_mode("steps20", actual, production_rows)
            result["screens"]["steps20"] = rows
            safety["steps20"] = safe
            selected = "steps20" if safe else None
        result["safe_actual_plus_4"] = safety
        result["selected_mode"] = selected

        leaf_stage = {}
        for mode in ("A_steps22", "B_skip_repair", "AB_steps22_skip_repair"):
            leaf_stage[mode] = base.paired_functions(
                lambda: ORIGINAL_E507(leaves),
                lambda mode=mode: LEAVES[mode](leaves),
                12,
                f"leaf_{mode}",
            )
        if "steps20" in safety:
            leaf_stage["steps20"] = base.paired_functions(
                lambda: ORIGINAL_E507(leaves),
                lambda: LEAVES["steps20"](leaves),
                12,
                "leaf_steps20",
            )
        result["leaf_stage12"] = leaf_stage

        if selected is None:
            result["decision"] = "NO_GO_NO_SAFE_CANDIDATE"
        else:
            isolation_modes = [
                "A_steps22",
                "B_skip_repair",
                "AB_steps22_skip_repair",
            ]
            if "steps20" in safety:
                isolation_modes.append("steps20")
            result["isolation_by_mode"] = {
                mode: base.isolation_checks(mode) for mode in isolation_modes
            }
            result["isolation"] = result["isolation_by_mode"][selected]
            isolation_ok = all(
                row["checker"][0]
                and row["finite"]
                and row["candidate_activations"] == 0
                and row["candidate_leaf_calls"] == 0
                for row in result["isolation"].values()
            )
            result["parent32"] = base.paired_functions(
                lambda: base.parent(actual, "production"),
                lambda: base.parent(actual, selected),
                32,
                "parent",
            )
            # B is safe independently even when A+B is not.  Benchmark it as
            # a possible replacement for A rather than silently discarding a
            # stronger standalone leaf result.  This remains a fixed whole-
            # batch route with no host-side row selection or synchronization.
            if safety.get("B_skip_repair", False):
                result["standalone_B_parent32"] = base.paired_functions(
                    lambda: base.parent(actual, "production"),
                    lambda: base.parent(actual, "B_skip_repair"),
                    32,
                    "parent_B",
                )
                b_timing = result["standalone_B_parent32"]
                result["standalone_B_gates"] = {
                    "actual_plus_4_strict_finite_masks_equal": safety[
                        "B_skip_repair"
                    ],
                    "mixed1024_dense2048_zero_candidate_activation": (
                        all(
                            row["checker"][0]
                            and row["finite"]
                            and row["candidate_activations"] == 0
                            and row["candidate_leaf_calls"] == 0
                            for row in result["isolation_by_mode"][
                                "B_skip_repair"
                            ].values()
                        )
                    ),
                    "parent_saving_at_least_0_3_ms": (
                        b_timing["median_paired_saving_ms"] >= 0.3
                    ),
                    "parent_candidate_wins_at_least_20_of_32": (
                        b_timing["candidate_wins"] >= 20
                    ),
                }
            parent_timing = result["parent32"]
            result["gates"] = {
                "selected_actual_plus_4_strict_finite_masks_equal": safety[selected],
                "mixed1024_dense2048_zero_candidate_activation": isolation_ok,
                "parent_saving_at_least_0_3_ms": (
                    parent_timing["median_paired_saving_ms"] >= 0.3
                ),
                "parent_candidate_wins_at_least_20_of_32": (
                    parent_timing["candidate_wins"] >= 20
                ),
            }
            result["decision"] = (
                "GO" if all(result["gates"].values()) else "NO_GO"
            )

        result["submission_sha256_after"] = base.source_hash()
        base.assert_hash("finish")
        RESULT_PATH.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n"
        )
        print(
            json.dumps(
                {
                    "decision": result["decision"],
                    "safe": safety,
                    "repair_ablation_suitable": repair_ablation_suitable,
                    "selected_mode": selected,
                    "parent_saving_ms": result.get("parent32", {}).get(
                        "median_paired_saving_ms"
                    ),
                    "parent_wins": result.get("parent32", {}).get(
                        "candidate_wins"
                    ),
                    "gates": result.get("gates"),
                    "standalone_B_saving_ms": result.get(
                        "standalone_B_parent32", {}
                    ).get("median_paired_saving_ms"),
                    "standalone_B_gates": result.get("standalone_B_gates"),
                },
                indent=2,
            ),
            flush=True,
        )
    finally:
        base.patched = original_base_patched
        sub._dense_1024_specialized = ORIGINAL_DENSE
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_E507
        sub._asymmetric_split_finish = ORIGINAL_FINISH


if __name__ == "__main__":
    main()
