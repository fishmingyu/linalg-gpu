"""E1426: accurate owned complete QR using FP32 panel updates and replay."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from research import e1395_exact31_deeper_sign as owned
from research.e1397_exact31_oracle_median_center import exact_stats
from research import e1404_oracle_dense_seed_policy as policy
from research.e1411_rankdef_boundary_diagnostic import identity_boundary


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1426_ieee_panel_complete_qr.json"
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_CHILD_COMPLETE = sub._lapack_active256_complete
ORIGINAL_FAST_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_BOUNDARY = sub._e204_rankdef_n96_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def ieee_panel_complete(matrix):
    batch, rows, active = matrix.shape
    if rows != 512 or active != 256 or not matrix.is_contiguous():
        raise ValueError("expected contiguous 512x256")
    source = matrix
    h = torch.empty_like(source)
    tau = torch.zeros((batch, 256), device=matrix.device)
    panels = sub._lapack_active256_panel_kernels()
    _, t96 = sub._n352_gau_t_kernels()
    t64 = sub._active352_t64_kernel()
    nodes = []
    offset = 0
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        for index, width in enumerate((96, 96, 64)):
            panel_rows = 512 - offset
            v32 = h.new_empty(batch, width, panel_rows).transpose(1, 2)
            v16 = h.new_empty(
                batch, width, panel_rows, dtype=torch.float16
            ).transpose(1, 2)
            panels[index].launch(
                (batch, 1, 1), ((width // 8) * 32, 1, 1),
                (source[:, offset:, offset:offset + width],
                 h[:, offset:, offset:offset + width],
                 tau[:, offset:offset + width], v32, v16),
                shared_mem=(panel_rows * width + width) * 4 + width * 8,
            )
            gram = v32.mT @ v32
            triangular = torch.empty_like(gram)
            if width == 64:
                t64.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (gram, tau[:, offset:offset + width], triangular,
                     int(tau.stride(0))), shared_mem=36864,
                )
            else:
                t96.launch(
                    (batch, 1, 1), (512, 1, 1),
                    (gram, tau[:, offset:offset + width], triangular,
                     int(tau.stride(0))), shared_mem=36864,
                )
                middle = gram[:, 64:, :64] @ triangular[:, :64, :64]
                torch.baddbmm(
                    triangular[:, 64:, :64], triangular[:, 64:, 64:],
                    middle, beta=0.0, alpha=-1.0,
                    out=triangular[:, 64:, :64],
                )
            nodes.append((offset, v32, triangular))
            if offset + width < 256:
                trailing_input = source[:, offset:, offset + width:256]
                trailing_output = h[:, offset:, offset + width:256]
                transformed = triangular @ (v32.mT @ trailing_input)
                torch.baddbmm(
                    trailing_input, v32, transformed, beta=1.0, alpha=-1.0,
                    out=trailing_output,
                )
            source = h
            offset += width
        q = sub._e162_batched_identity512(batch, matrix.device)
        first_replay = True
        for offset, v32, triangular in reversed(nodes):
            if offset:
                active_q = q[:, offset:, offset:]
                transformed = (triangular.mT @ v32.mT if first_replay else
                               triangular.mT @ (v32.mT @ active_q))
            else:
                active_q = q
                transformed = triangular.mT @ (v32.mT @ active_q)
            torch.baddbmm(
                active_q, v32, transformed, beta=1.0, alpha=-1.0,
                out=active_q,
            )
            first_replay = False
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def candidate_policy(random_seed):
    policy.ROOT_RANDOM = random_seed
    policy.CHILD_RANDOM = random_seed

    def wrapper(matrix, *args, **kwargs):
        kwargs["lanczos_stats_fn"] = exact_stats
        kwargs["center_mode"] = "lanczos"
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            return policy.POLICY_SPLIT(matrix, *args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(previous)

    sub._lapack_active256_complete = ieee_panel_complete
    sub.spectral_split_fast_cholesky = wrapper
    try:
        yield
    finally:
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT
        sub._lapack_active256_complete = ORIGINAL_CHILD_COMPLETE


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, profiles, _ = screen.exact_input_and_profiles()
    sub._e507_dense1024_leaf_eigh_skip_newton = sub._dense1024_leaf_eigh
    sub._e204_rankdef_n96_eigh = identity_boundary
    rows = []
    for profile in ("rowscale", "band", "psd", "rankdef", "nearrank",
                    "spectrum"):
        indices = [i for i, value in enumerate(profiles) if value == profile]
        data = exact.index_select(
            0, torch.tensor(indices, device=exact.device)
        ).contiguous()
        try:
            with candidate_policy(profile == "band"):
                output = owned.candidate(data, 20, 22, False)
            row = {
                "profile": profile,
                "count": len(indices),
                "checker": list(check_implementation(data, output)),
                "finite": bool(torch.isfinite(output[0]).all() and
                               torch.isfinite(output[1]).all()),
                "error": None,
            }
        except Exception as error:
            torch.cuda.synchronize()
            row = {
                "profile": profile,
                "count": len(indices),
                "checker": [False, "exception"],
                "finite": False,
                "error": repr(error),
            }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    sub._e204_rankdef_n96_eigh = ORIGINAL_BOUNDARY
    sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_FAST_LEAF
    OUTPUT.write_text(json.dumps({
        "experiment": "E1426 IEEE panel complete QR",
        "submission_sha256": EXPECTED,
        "profiles": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
