"""Probe no-new-GEMM risk scalars for selective E635 certification."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = (
    "35397bead23b7e68d7a81a4339291e96439402c897f2afa1b7f8cd0298e11831"
)
OUTPUT = ROOT / "results/e635_mixed512_lowrank_risk_probe.json"
DECLARED_SEED = 770001
DATASETS = (
    ("actual", None),
    ("rotation17", 17),
    ("rotation5907", 5907),
    ("rotation99173", 99173),
    ("rotation20260703", 20260703),
    ("robustness_seed1", 1),
)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {actual}")


def build_probe_positive():
    source = inspect.getsource(sub._e212_mixed_positive384_eigh)
    source = source.replace(
        "def _e212_mixed_positive384_eigh(",
        "def _e635_probe_positive384_eigh(",
        1,
    )
    old = '''    off_diagonal = rayleigh - torch.diag_embed(values)
    indices = off_diagonal.square().sum(dim=-1).topk(
        16, dim=-1
    ).indices'''
    new = '''    off_diagonal = rayleigh - torch.diag_embed(values)
    row_energy = off_diagonal.square().sum(dim=-1)
    indices = row_energy.topk(16, dim=-1).indices
    scale = values.abs().amax(dim=1).clamp_min(1.0e-30)
    top1_normalized = row_energy.amax(dim=1).sqrt() / scale
    top17_normalized = row_energy.topk(17, dim=-1).values[:, 16].sqrt() / scale'''
    if source.count(old) != 1:
        raise RuntimeError("positive row-energy anchor changed")
    source = source.replace(old, new, 1)
    old = '''    local_values, rotation = torch.linalg.eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)'''
    new = '''    local_diagonal = local.diagonal(dim1=-2, dim2=-1)
    local_off_diagonal = local - torch.diag_embed(local_diagonal)
    local_offdiag_normalized = (
        local_off_diagonal.square().sum(dim=(-2, -1)).sqrt() / scale
    )
    sorted_selected_values = local_diagonal.sort(dim=1).values
    local_values, rotation = torch.linalg.eigh(local)
    value_correction_normalized = (
        (local_values - sorted_selected_values).abs().amax(dim=1) / scale
    )
    rotation_mix = (
        1.0 - rotation.abs().amax(dim=1)
    ).amax(dim=1)
    vectors.scatter_(2, gather, selected @ rotation)'''
    if source.count(old) != 1:
        raise RuntimeError("positive local-repair anchor changed")
    source = source.replace(old, new, 1)
    old = "    return vectors, values"
    new = '''    diagnostics = torch.stack(
        (
            top1_normalized,
            top17_normalized,
            local_offdiag_normalized,
            value_correction_normalized,
            rotation_mix,
        ),
        dim=1,
    )
    return vectors, values, diagnostics'''
    if source.count(old) != 1:
        raise RuntimeError("positive return anchor changed")
    source = source.replace(old, new, 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["_e635_probe_positive384_eigh"]


PROBE_POSITIVE = build_probe_positive()
sub._e635_probe_positive384_eigh = PROBE_POSITIVE
sub._e635_probe_sink = []


def build_probe_lowrank():
    source = inspect.getsource(sub._e212_mixed_lowrank512)
    source = source.replace(
        "def _e212_mixed_lowrank512(",
        "def _e635_probe_lowrank512(",
        1,
    )
    old = '''        rotation, positive_values = _e212_mixed_positive384_eigh(
            projected
        )'''
    new = '''        rotation, positive_values, diagnostics = (
            _e635_probe_positive384_eigh(projected)
        )'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank positive-call anchor changed")
    source = source.replace(old, new, 1)
    old = '''        return _certify_eigh_output(
            data,
            vectors,
            values,
            windows=(
                (1, 4, -8, 8),
                (7, 16, -4, 4),
                (5, 8, -8, 8),
                (13, 16, -4, 4),
                (1, 1, -40, 0),
            ),
            eigen_margin=0.90,
        )'''
    new = '''        _e635_probe_sink.append(diagnostics)
        return vectors, values'''
    if source.count(old) != 1:
        raise RuntimeError("lowrank certificate anchor changed")
    source = source.replace(old, new, 1)
    namespace = {}
    exec(source, sub.__dict__, namespace)
    return namespace["_e635_probe_lowrank512"]


PROBE_LOW = build_probe_lowrank()


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


def lowrank_group(matrix: torch.Tensor):
    mask = sub.mixed_profile_masks(matrix)["lowrank"]
    return matrix[mask].contiguous(), int(mask.sum().item())


@torch.no_grad()
def per_row_eigen_scaled(
    matrix: torch.Tensor,
    output: tuple[torch.Tensor, torch.Tensor],
    chunk: int = 8,
) -> torch.Tensor:
    q, values = output
    rows = []
    eps = torch.finfo(torch.float32).eps
    n = matrix.shape[-1]
    for begin in range(0, matrix.shape[0], chunk):
        end = min(begin + chunk, matrix.shape[0])
        a = matrix[begin:end].double()
        local_q = q[begin:end].double()
        local_values = values[begin:end].double()
        residual = torch.linalg.matrix_norm(
            a @ local_q - local_q * local_values[:, None, :],
            ord=1,
            dim=(-2, -1),
        )
        scale = torch.linalg.matrix_norm(a, ord=1, dim=(-2, -1))
        rows.append(residual / (eps * n * scale.clamp_min(1.0e-30)))
    return torch.cat(rows)


def tensor_list(value: torch.Tensor) -> list[float]:
    return [float(item) for item in value.detach().cpu().tolist()]


@torch.no_grad()
def main() -> None:
    require_hash("start")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if str(props.uuid) != "d48750bd-4fd9-e0cc-f722-20f4efab25bf":
        raise RuntimeError(f"wrong GPU: {props.uuid}")
    if (
        torch.cuda.current_stream().cuda_stream
        != torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("non-default stream")

    rows = []
    names = (
        "top1_normalized",
        "top17_normalized",
        "local_offdiag_normalized",
        "value_correction_normalized",
        "rotation_mix",
    )
    for name, global_seed in DATASETS:
        declared = (
            DECLARED_SEED
            if global_seed is None
            else _combine(DECLARED_SEED, global_seed)
        )
        matrix = matrix_for(declared)
        lowrank, count = lowrank_group(matrix)
        sub._e635_probe_sink.clear()
        output = PROBE_LOW(lowrank)
        torch.cuda.synchronize()
        if len(sub._e635_probe_sink) != 1:
            raise RuntimeError("diagnostic sink did not receive one tensor")
        diagnostics = sub._e635_probe_sink.pop()
        scaled = per_row_eigen_scaled(lowrank, output)
        checker = check_implementation(lowrank, output)
        failed = scaled > 200.0
        row = {
            "name": name,
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "lowrank_count": count,
            "raw_candidate_checker": checker,
            "failed_count": int(failed.sum().item()),
            "failed_indices": [
                int(item) for item in torch.nonzero(failed)[:, 0].cpu().tolist()
            ],
            "eigen_scaled": tensor_list(scaled),
            "diagnostics": {
                metric: tensor_list(diagnostics[:, index])
                for index, metric in enumerate(names)
            },
        }
        rows.append(row)
        maxima = {
            metric: float(diagnostics[:, index].amax().item())
            for index, metric in enumerate(names)
        }
        failed_details = []
        for failed_index in row["failed_indices"]:
            failed_details.append(
                {
                    "index": failed_index,
                    "eigen_scaled": float(scaled[failed_index].item()),
                    **{
                        metric: float(diagnostics[failed_index, index].item())
                        for index, metric in enumerate(names)
                    },
                }
            )
        row["maxima"] = maxima
        row["failed_details"] = failed_details
        print(
            f"dataset={name} count={count} failed={row['failed_count']} "
            f"max_scaled={float(scaled.amax().item()):.6g} "
            f"max_top17={maxima['top17_normalized']:.6g}",
            flush=True,
        )
        del output, diagnostics, scaled, lowrank, matrix
        require_hash(name)

    result = {
        "experiment": "E635_mixed512_lowrank_risk_probe",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {"name": props.name, "uuid": str(props.uuid)},
        "default_stream_verified": True,
        "new_large_gemm_in_risk_signal": False,
        "metric_order": list(names),
        "rows": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT", flush=True)
    for row in rows:
        print(
            json.dumps(
                {
                    "name": row["name"],
                    "count": row["lowrank_count"],
                    "checker": row["raw_candidate_checker"],
                    "failed_details": row["failed_details"],
                    "maxima": row["maxima"],
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
