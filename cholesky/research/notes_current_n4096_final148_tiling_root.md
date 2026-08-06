# n4096 final-wave 148-program tiling promotion

Date: 2026-07-29.

The online reference point reported by the user is 201 us over the 15
leaderboard cases.  This checkpoint changes only the resident-program count
of the `n=4096, batch=1` final sparse wave from 140 to 148.  The wave has 296
tiles, so the Modal B200's 148 SMs receive exactly two tiles per CTA.  There
is no grid barrier in this kernel; the earlier persistent-grid deadlock does
not apply.

## Same-device component A/B

The official final-wave kernel, original mapping, official benchmark input,
4-GiB cold flush, and 80 alternating rounds gave:

| programs | median us | mean us | best us |
|---:|---:|---:|---:|
| 124 | 54.848 | 55.107 | 52.992 |
| 128 | 52.928 | 53.104 | 50.816 |
| 132 | 53.328 | 53.379 | 50.784 |
| 136 | 53.600 | 53.902 | 51.552 |
| 140 | 52.832 | 52.855 | 50.592 |
| 144 | 53.040 | 53.079 | 51.200 |
| 148 | 46.352 | 46.430 | 42.784 |
| 152 | 45.824 | 45.926 | 44.032 |

The local GB200 has 152 SMs, explaining its 152-program optimum.  The
submission uses 148, matching Modal rather than the local topology.

Using the prior event decomposition (39.585 us final wave and 246.819 us
whole `n4096,b1` case), the measured component ratio projects the case to
about 241.96 us.  Applied to one of 15 cases, the user-reported 201 us online
geomean projects to roughly 200.74 us.  This remains a projection until an
online run.

## Gates

- `submission.py` and `submission_e2e.py` are byte-identical.
- SHA-256:
  `5263bf23f135fc46fd6986d8bd577912ff1d9eaab02ee991ce78a817cb8102ec`.
- Size: 999,354 bytes each, below 1 MiB.
- Forbidden execution-token scan: clean.
- KernelGuard default and strict: valid, zero matches; guard code hash
  `146d2d57a1217ff0`.
- Official correctness: 17/17.
- Targeted checks:
  - `n4096,b1,cond2,seed48096`: residual 17.8;
  - `n4096,b2,cond2,seed514096`: residual 19.3;
  - `n4096,b1,cond3,seed58097`: residual 18.9.
- All 15 leaderboard benchmark shapes completed and passed their checker.

## Other tiling evidence

The representation-aware fifth-wave prototype proved the fixed two-workspace
midpoint/delta identity over the full 16-case oracle set.  A native raw
cross-Gram kernel matches the oracle to `1.19e-7`; descending-K task order
improves its raw latency by about 4 us.  A triangular pack grid reduced its
standalone pack from roughly 33 us to about 20 us.  Even so, the stable
pack-plus-cross path remains around 3--7 us slower than the incumbent final
wave and is not promoted.

The attempted fine-grained PDL tile handoff loses the raw template's required
grid-dependency semantics and fails numerical validation.  Arbitrary
descending remaps of the existing warp-specialized TMA kernel can also cause
an illegal access.  Neither is submission-safe.

The remaining meaningful tiling knobs are:

1. the already validated `n1024,b4` WS K32/stage5 compiler canary, projected
   independently to about 200.09 us online if Modal accepts it;
2. topology-aware but compiler-safe scheduling for the large terminal waves;
3. fusion that changes producer/consumer ownership rather than another
   ordinary block/stage sweep.

Basic `n4096` block, stage, register-cap, pack-shape, and unrestricted mapping
order sweeps are now closed.
