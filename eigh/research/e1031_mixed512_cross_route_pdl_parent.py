"""Full mixed512 parent with band-chase/n320 cross-route PDL overlap."""

from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1030_mixed512_cross_route_pdl_stage import BAND
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "d51ef4b58db2de2e3abf71a300e2f76145f15d323a8eee38d010ca0b915cfaff"
OUTPUT = ROOT / "results/e1031_mixed512_cross_route_pdl_parent_d51ef4b5.json"
ORIGINAL = sub._mixed512_eigh_scheduled


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def dense_pre(matrix):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = matrix @ matrix[:, :, :320]
        basis = sub.normalize_columns_(basis)
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ matrix @ top
        return matrix, top, tail, projected
    finally:
        torch.set_float32_matmul_precision(previous)


def n320_workspaces(projected):
    batch = projected.shape[0]
    vectors = torch.empty_like(projected)
    values = torch.empty((batch, 320), device=projected.device)
    saved = torch.empty_like(projected)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=projected.device, dtype=torch.int64)
    return vectors, values, saved, diagonal, off, timers


def launch_n320(projected, dependent):
    vectors, values, saved, diagonal, off, timers = n320_workspaces(projected)
    launch = sub._e147_reduce320_kernel().launch_pdl if dependent else sub._e147_reduce320_kernel().launch
    launch(
        (projected.shape[0], 1, 1), (1024, 1, 1),
        (projected, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    sub._e147_solve320_kernel().launch(
        (projected.shape[0] * 2, 1, 1), (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return vectors, values, saved


def finish_n320(state, raw):
    matrix, top, tail, _ = state
    vectors, top_values, saved = raw
    rotation = sub._tensor_wy_backtransform_saved_(vectors, saved)
    top = top @ rotation
    vectors, values = sub._e159_dense512_merge(top, tail, top_values)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def overlap_exact_dense(dense_exact, band_input, repair_prefix_count, state):
    if dense_exact.shape[0]:
        reduced, panels = sub.dense_to_band32(
            dense_exact, precision="tf32x3"
        )
    else:
        reduced, panels = dense_exact, []
    common_band = torch.cat((reduced, band_input), dim=0)
    count = common_band.shape[0]

    band_output = None
    reflectors = None
    raw = None
    if state is not None:
        vectors320, values320, saved320, diagonal320, off320, timers320 = (
            n320_workspaces(state[3])
        )
        sub._e147_reduce320_kernel().launch(
            (state[3].shape[0], 1, 1), (1024, 1, 1),
            (state[3], saved320, diagonal320, off320, timers320),
            shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
        )
    if count:
        band_output = common_band.clone()
        reflectors = torch.empty(
            (count, 512, 16, 64), device=common_band.device
        )
        BAND.launch(
            (count * 8, 1, 1), (512, 1, 1),
            (band_output, reflectors),
        )
    if state is not None:
        solve_launch = (
            sub._e147_solve320_kernel().launch_pdl
            if count else sub._e147_solve320_kernel().launch
        )
        solve_launch(
            (state[3].shape[0] * 2, 1, 1), (512, 1, 1),
            (saved320, diagonal320, off320, vectors320, values320, timers320),
            shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
        )
        raw = vectors320, values320, saved320
    unified = finish_n320(state, raw) if state is not None else None

    if count:
        tridiagonal = band_output
        vectors = torch.empty_like(common_band)
        values = torch.empty((count, 512), device=common_band.device)
        workspace = torch.empty_like(common_band)
        sub._e187_mixed_tridiag24_kernel().launch(
            (count * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
            (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
            (tridiagonal, vectors, values, workspace),
        )
        if repair_prefix_count:
            repaired_vectors, repaired_values = sub._e095_repair_cluster128(
                tridiagonal[:repair_prefix_count].contiguous(),
                vectors[:repair_prefix_count].contiguous(),
                values[:repair_prefix_count].contiguous(),
            )
            vectors[:repair_prefix_count] = repaired_vectors
            values[:repair_prefix_count] = repaired_values
        dense_count = dense_exact.shape[0]
        if band_input.shape[0]:
            vectors[dense_count:] = sub._band16_repair_twisted512(
                vectors[dense_count:].contiguous(),
                values[dense_count:].contiguous(),
                gap=1.0e-4,
            )
        vectors = sub._e243_band32_sparse_wy_replay(vectors, reflectors)
        if dense_count:
            dense_vectors = sub.dense_panel_backtransform(
                vectors[:dense_count].contiguous(), panels, precision="highest"
            )
        else:
            dense_vectors = vectors[:0]
        dense_exact_output = (dense_vectors, values[:dense_count])
        band_result = (vectors[dense_count:], values[dense_count:])
    else:
        empty = dense_exact.new_empty((0, 512))
        dense_exact_output = (dense_exact, empty)
        band_result = (band_input, empty)

    return dense_exact_output, band_result, unified


def build_scheduler():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _mixed512_eigh_scheduled ", "def e1031_scheduler ", 1
    )
    old_call = """    dense_exact_output ,band_output =_mixed512_owned_exact_packed (dense_exact ,band_input ,counts [1 ],)"""
    new_call = """    unified_input =torch .cat ((dense_input ,psd_input ),dim =0 )
    dense_state =dense_pre (unified_input )if unified_input .shape [0 ]else None
    dense_exact_output ,band_output ,unified_result =overlap_exact_dense (dense_exact ,band_input ,counts [1 ],dense_state )"""
    if source.count(old_call) != 1:
        raise RuntimeError("exact-call anchor changed")
    source = source.replace(old_call, new_call, 1)
    old_dense = """    unified_input =torch .cat ((dense_input ,psd_input ),dim =0 )
    if unified_input .shape [0 ]:
        unified_vectors ,unified_values =mixed_dense_fast (unified_input ,hybrid_solver =hybrid_eigh_512 )
        dense_count =dense_input .shape [0 ]
        dense_output =(unified_vectors [:dense_count ],unified_values [:dense_count ],)
        psd_output =(unified_vectors [dense_count :],unified_values [dense_count :],)
    else :
        empty_values =data .new_empty ((0 ,n ))
        dense_output =(dense_input ,empty_values ,)
        psd_output =(psd_input ,empty_values )"""
    new_dense = """    if unified_result is not None :
        unified_vectors ,unified_values =unified_result
        dense_count =dense_input .shape [0 ]
        dense_output =(unified_vectors [:dense_count ],unified_values [:dense_count ],)
        psd_output =(unified_vectors [dense_count :],unified_values [dense_count :],)
    else :
        empty_values =data .new_empty ((0 ,n ))
        dense_output =(dense_input ,empty_values ,)
        psd_output =(psd_input ,empty_values )"""
    if source.count(old_dense) != 1:
        raise RuntimeError("dense block anchor changed")
    source = source.replace(old_dense, new_dense, 1)
    namespace = dict(sub.__dict__)
    namespace.update(
        dense_pre=dense_pre,
        overlap_exact_dense=overlap_exact_dense,
    )
    exec(source, namespace)
    return namespace["e1031_scheduler"]


CANDIDATE = build_scheduler()


@contextmanager
def patched(enabled):
    sub._mixed512_eigh_scheduled = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); value = fn(); end.record(); end.synchronize(); del value
    return float(begin.elapsed_time(end))


def paired(data, repeats=24):
    for enabled in (False, True, True, False):
        parent(data, enabled)
    rows = []
    for index in range(repeats):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(lambda enabled=enabled: parent(data, enabled)) for enabled in order}
        rows.append(row)
    savings = [row[False] - row[True] for row in rows]
    return {
        "base_median_ms": statistics.median(row[False] for row in rows),
        "candidate_median_ms": statistics.median(row[True] for row in rows),
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
    }


def matrix_for(rotation=None):
    seed = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(seed), "mixed")


def main():
    if source_hash() != EXPECTED:
        raise RuntimeError("submission source changed")
    torch.set_grad_enabled(False)
    data = matrix_for()
    captured = {}
    original_exact = sub._mixed512_owned_exact_packed
    original_dense = sub.mixed_dense_fast

    def capture_exact(dense_exact, band_input, repair_prefix_count):
        captured["exact"] = (
            dense_exact.detach().clone(),
            band_input.detach().clone(),
            repair_prefix_count,
        )
        return original_exact(dense_exact, band_input, repair_prefix_count)

    def capture_dense(matrix, **kwargs):
        captured["dense"] = matrix.detach().clone()
        return original_dense(matrix, **kwargs)

    sub._mixed512_owned_exact_packed = capture_exact
    sub.mixed_dense_fast = capture_dense
    try:
        parent(data, False)
    finally:
        sub._mixed512_owned_exact_packed = original_exact
        sub.mixed_dense_fast = original_dense
    dense_exact, band_input, repair_prefix_count = captured["exact"]
    unified = captured["dense"]

    def serial_routes():
        return (
            original_exact(dense_exact, band_input, repair_prefix_count),
            original_dense(unified, hybrid_solver=sub.hybrid_eigh_512),
        )

    def overlap_routes():
        state = dense_pre(unified)
        return overlap_exact_dense(
            dense_exact, band_input, repair_prefix_count, state
        )

    serial_output = serial_routes()
    overlap_output = overlap_routes()
    torch.cuda.synchronize()

    def tensors(value):
        if isinstance(value, torch.Tensor):
            return [value]
        result = []
        for item in value:
            result.extend(tensors(item))
        return result

    serial_tensors = tensors(serial_output)
    overlap_tensors = tensors(overlap_output)
    output = parent(data, True)
    report = {
        "experiment": "E1031 mixed512 cross-route PDL parent",
        "submission_sha256": EXPECTED,
        "checker": list(check_implementation(data, output)),
        "route_subgraph": {
            "shapes": {
                "band": list(band_input.shape),
                "unified": list(unified.shape),
            },
            "max_differences": [
                float((a - b).abs().amax()) if a.numel() else 0.0
                for a, b in zip(serial_tensors, overlap_tensors)
            ],
            "timing": {
                "serial_samples_ms": [elapsed(serial_routes) for _ in range(12)],
                "overlap_samples_ms": [elapsed(overlap_routes) for _ in range(12)],
            },
        },
        "timing": paired(data),
        "rotations": [],
    }
    if report["checker"][0] and report["timing"]["paired_saving_ms"] > 0.5:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix_for(rotation)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(local, parent(local, True))),
            }
            report["rotations"].append(row)
            if not row["checker"][0]:
                break
    report["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
