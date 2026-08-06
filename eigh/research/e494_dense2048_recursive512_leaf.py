"""Replace dense2048's exact n512 leaves with one more spectral split."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def recursive_leaf(
    data, sign_steps=5, range_steps=8, boundary=0, newton=0,
    low_precision_sign=True, center_mode="adaptive",
    center_probe_iterations=7, uniform_density_factor=1.1,
):
    basis, children = sub.spectral_split_fast_cholesky(
        data,
        sign_iterations=sign_steps,
        range_iterations=range_steps,
        reorthogonalize_every=4,
        range_cholesky_passes=1,
        final_cholesky_passes=1,
        skip_final_high_checkpoint=True,
        lanczos_steps=3,
        lanczos_probes=2,
        fused_sign_update=True,
        power_range_iteration=True,
        center_mode=center_mode,
        center_probe_iterations=center_probe_iterations,
        uniform_density_factor=uniform_density_factor,
        low_precision_sign=low_precision_sign,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=sub._e084_cholesky_orthonormalize256,
    )
    child_values, child_vectors = sub._e208_dense1024_leaf_eigh(children)
    batch = data.shape[0]
    vectors = torch.cat(
        (
            basis[:, :, :256] @ child_vectors[:batch],
            basis[:, :, 256:] @ child_vectors[batch:],
        ),
        dim=-1,
    )
    values = torch.cat(
        (child_values[:batch], child_values[batch:]), dim=-1
    )
    if newton:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        for _ in range(newton):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    if boundary:
        begin, end = 256 - boundary, 256 + boundary
        window = vectors[:, :, begin:end]
        local_values, rotation = torch.linalg.eigh(
            window.mT @ data @ window
        )
        vectors = vectors.clone()
        values = values.clone()
        vectors[:, :, begin:end] = window @ rotation
        values[:, begin:end] = local_values
    values, order = values.sort(dim=-1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 512, -1)
    )
    return vectors, values


ORIGINAL = sub._e503_large_dense_recursive512_leaf


def make_candidate(
    sign_steps, range_steps, boundary=0, newton=0,
    low_precision_sign=True, center_mode="adaptive",
    center_probe_iterations=7, uniform_density_factor=1.1,
):
    return lambda data: recursive_leaf(
        data, sign_steps, range_steps, boundary, newton,
        low_precision_sign, center_mode,
        center_probe_iterations, uniform_density_factor,
    )


@contextmanager
def patched(function):
    sub._e503_large_dense_recursive512_leaf = function
    try: yield
    finally: sub._e503_large_dense_recursive512_leaf = ORIGINAL


def parent(data, function=None):
    if function is None: return sub.custom_kernel(data)
    with patched(function): return sub.custom_kernel(data)


@torch.no_grad()
def raw_parent(data, function):
    def orthogonalize_large(matrix, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_large,
        leaf_solver=function,
    )


@torch.no_grad()
def diagnostic_scores(data, vectors, values):
    _, n, _ = data.shape
    probes = sub._rademacher_probes(n, 16, data.device)
    source_probe = data @ probes
    compressed_vectors = vectors @ probes
    compressed_scaled_vectors = (vectors * values[:, None, :]) @ probes
    compressed_residual = data @ compressed_vectors - compressed_scaled_vectors
    eigen_score = (
        compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1)
    )
    orthogonality = (
        vectors.mT @ compressed_vectors - probes
    ).square().sum(dim=1).sqrt().amax(dim=1)
    split_centers = torch.tensor((n // 4, n // 2, 3 * n // 4), device=data.device)
    offsets = torch.arange(-2, 2, device=data.device)
    indices = (split_centers[:, None] + offsets[None, :]).reshape(-1)
    selected_vectors = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    boundary_residual = data @ selected_vectors - selected_vectors * selected_values[:, None, :]
    boundary_score = (
        boundary_residual.abs().sum(dim=1).amax(dim=1)
        / data.abs().sum(dim=1).amax(dim=1)
    )
    return eigen_score, orthogonality, boundary_score


def timed(function, repeats=9):
    function(); torch.cuda.synchronize(); samples=[]
    for _ in range(repeats):
        clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
        a.record(); output=function(); b.record(); b.synchronize(); samples.append(a.elapsed_time(b)); del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data=generate_input(8,2048,1,benchmark_input_seed(224466),"dense")
    captured={}
    def capture(leaves):
        captured["leaves"]=leaves
        return ORIGINAL(leaves)
    with patched(capture): parent(data)
    leaves=captured["leaves"]
    variants=[("production",None)] + [
        (
            f"u1_probe{probes}_factor{factor}",
            make_candidate(
                6, 8, newton=1, center_mode="uniform_newton",
                center_probe_iterations=probes,
                uniform_density_factor=factor,
            ),
        )
        for probes, factor in (
            (4,1.1),(5,1.1),(6,1.1),
        )
    ]
    for name,function in variants:
        leaf_fn=ORIGINAL if function is None else function
        try:
            median,samples=timed(lambda f=leaf_fn:f(leaves),repeats=7)
            print(f"leaf {name} median={median:.6f} samples={samples}",flush=True)
            leaf_vectors, leaf_values = leaf_fn(leaves)
            identity = torch.eye(512, device=leaves.device)[None]
            gram_error = (leaf_vectors.mT @ leaf_vectors - identity).abs().amax(dim=(1,2))
            residual = (
                leaves @ leaf_vectors
                - leaf_vectors * leaf_values[:, None, :]
            ).abs().sum(dim=1).amax(dim=1)
            scale = leaves.abs().sum(dim=1).amax(dim=1)
            relative = residual / scale
            print(
                f"leafdiag {name} gram_max={gram_error.max().item():.6g} "
                f"gram_median={gram_error.median().item():.6g} "
                f"relative_max={relative.max().item():.6g} "
                f"relative_median={relative.median().item():.6g}", flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize(); print(f"leaf {name} ERROR {type(error).__name__}: {error}",flush=True)
    for name, function in variants[1:]:
        raw_vectors, raw_values = raw_parent(data, function)
        scores = diagnostic_scores(data, raw_vectors, raw_values)
        print(
            f"raw {name} scores="
            f"{tuple(t.detach().cpu().tolist() for t in scores)} "
            f"check={check_implementation(data, (raw_vectors, raw_values))}",
            flush=True,
        )
    valid=[]
    for name,function in variants:
        try: parent(data,function); valid.append((name,function))
        except Exception as error:
            torch.cuda.synchronize(); print(f"warm {name} ERROR {type(error).__name__}: {error}",flush=True)
    samples={name:[] for name,_ in valid}
    for repeat in range(12):
        order=valid if repeat%2==0 else reversed(valid)
        for name,function in order:
            clear_l2_cache(); a=torch.cuda.Event(True); b=torch.cuda.Event(True)
            a.record(); output=parent(data,function); b.record(); b.synchronize(); samples[name].append(a.elapsed_time(b)); del output
    baseline=statistics.median(samples["production"])
    for name,function in valid:
        output=parent(data,function); median=statistics.median(samples[name])
        print(
            f"parent {name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check={check_implementation(data,output)}",flush=True,
        )


if __name__ == "__main__": main()
