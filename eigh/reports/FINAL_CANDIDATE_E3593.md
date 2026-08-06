# E3593 standalone geomean research candidate

## Decision

Keep the following file as the current standalone research candidate, but do
not promote it to `submission.py` yet:

`research/candidates/e3593_cuppen_dense116_submission.py`

An identical upload-facing copy is available at
`submission_e3593_cuppen_dense116.py`.

- size: `999,668` bytes;
- SHA256: `4f1b4f06b2c3799900c9b8eeb1e99e40176859df7b33e3b3c1259191f97c0d05`;
- stable read-only control SHA256:
  `9157bf06bc0621af69bec34f6b37e956b1f75eb2de31c7d3eba4a3bb91df1dd7`;
- default CUDA queue only; no explicit CUDA streams.

The candidate composes two independently positive changes:

1. the FP16 Cuppen consumer with geometry `m128/n32`, eight warps and two
   stages for the official mixed1024 route;
2. native width `116` for the dense512 tail.

The generator is `research/e3593_build_standalone_candidate.py`.

## Correctness and policy gates

- official suite: `39/39`;
- four global-seed rotations (`17`, `5907`, `99173`, `20260703`): `156/156`;
- full target-batch checks: dense512 `b640` and mixed1024 `b60` pass;
- Full13: `13/13` correct;
- Python compile, KernelGuard audit and explicit-stream scan pass.

Primary artifacts:

- `results/e3593_official39_final.log`;
- `results/e3593_official_rotations156_submit.json`;
- `results/e3593_standalone_full13_rerun.json`.

## Performance

The standalone candidate Full13 rerun is `6.607803 ms`.  The equivalent
runtime-composed source measured `6.598055 ms`.  A stable-source control in
the same session measured `6.594494 ms`; absolute Full13 movement is smaller
than the current node-frequency noise and is not sufficient evidence for a
promotion.

The component-level paired evidence is clearer:

- dense512 width `116`: `10.852048 -> 10.796176 ms`, median saving
  `0.055344 ms`, `96/96` paired wins;
- Cuppen FP16 consumer: median mixed1024 saving about `0.574 ms`, `155/155`
  paired wins in E3582.

These are safe incremental improvements, but they do not establish the active
`Full13 <= 6.52 ms` target.  Historical local-to-online drift also makes a
sub-`6.8 ms` leaderboard result unsafe to claim from the current measurements.

The exact upload-facing copy was subsequently submitted and scored `6960 us`.
This is consistent with the roughly `6949 us` mechanical projection being
smaller than online timing granularity/noise.  E3593 is therefore archived as
a correctness-safe asset, not an observed leaderboard improvement.

## FP8 and LAPACK closure

Scaled E4M3 root iteration was tested on LAPACK512 rather than rejected from
a microbenchmark alone.  Scaling brings the raw output close to the checker
boundary, but an unrepaired candidate still fails a rotated seed with scaled
eigen residual `227` versus the allowed `200`.  More importantly, a strict
upper-bound timing with both RR96 repair and final probing removed is still
about `4.54 ms` slower than the control.  FP8 is therefore closed for this
route on both correctness margin and parent-level economics.

The RR96 reduction oracle also closes the tempting repair shortcut.  RR32
leaves scaled residuals around `360--455`; even an oracle RR64 fails four of
five rotations at about `203--244`.  The error is dominated by the vector
subspace, so analytic eigenvalues or a smaller Rayleigh--Ritz boundary do not
recover enough accuracy.

Primary artifacts:

- `results/e3588_lapack_root_mixed_fp8_gate.json`;
- `results/e3589_lapack_root_scaled_fp8_gate.json`;
- `results/e3590_lapack_scaled_fp8_raw_output_gate.json`;
- `results/e3591_lapack_scaled_fp8_unrepaired_gate.json`;
- `results/e3592_lapack_rr96_rank_reduction_oracle.json`.

All changes remain under `research/`; `submission.py` was not written by this
experiment series.
