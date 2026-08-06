# Current case9 ordinary-pipeline W8/S5 candidate

Date: 2026-07-30

Research only. The accepted leaderboard-#1 root files were not modified:

```text
submission.py SHA-256
59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560
```

## Result

The Triton-3.7 compatibility fix correctly disabled warp specialization in
the three fragile case9 history reductions, but retained the old
four-warp/stage-seven launch point. That point is badly mismatched to the
ordinary pipeline.

The selected research candidate uses:

```text
history K tile       32
history warps         8
pipeline stages       5
history programs    139
warp specialization  off through the existing compatibility gate
```

Candidate:

```text
research/candidate_current_case9_nonws_w8s5_root.py
SHA-256 c6ba01b431d93c60eb2f1d778d5c2c6dc4664f1a51f042a41e8388191252cfb7
size    999,502 bytes
```

It changes only the `n=2048,batch>=8` TMA history launch constexprs. The
mathematics, task mapping, counter protocol, PDL topology, K32 reduction
order, and output bits are unchanged.

## Why it wins

Compiled resources:

| kernel | root W4/S7 | candidate W8/S5 |
|---|---:|---:|
| packed history shared | 229,456 B | 163,904 B |
| packed registers / spills | 255 / 72 B | 210 / 0 B |
| integrated history shared | 229,456 B | 163,904 B |
| integrated registers / spills | 255 / 106 B | 206 / 0 B |
| final history owner | 163,904 B, 151 regs, 0 spill | unchanged |

Both paths are one CTA per SM, but the candidate removes all local spill
traffic and reduces shared-memory pressure without re-entering Triton's
partitioned warp-specialized lowering.

## Performance

Five independent paired measurements, including true-4-GiB cold runs and
reversed artifact order, gave case9 candidate/root ratios:

```text
0.949967
0.955268
0.947667
0.952254
0.952133
```

The pooled ratio is `0.951447`, a **4.8553% case9 reduction**. Representative
120-pair true-4-GiB results:

| direction | root | W8/S5 |
|---|---:|---:|
| root loaded first | 426.950 us | 405.588 us |
| W8/S5 loaded first | 421.392 us | 402.542 us |

Only one of fifteen leaderboard entries changes. Applying the pooled ratio
to the historical 184.1-us local projection gives approximately
**183.49 us**, a 0.61-us geometric-mean improvement. Applying it to a
202-us compatibility projection gives about 201.33 us. Neither projection
is an online measurement.

## Neighbor closure

Ordinary K32:

| configuration | representative case9 |
|---|---:|
| W4/S7 root | 425.349 us |
| W8/S4 | 404.857 us |
| **W8/S5** | **403.089 us** |
| W8/S6 | 404.288 us |
| W8/S7 | 406.043 us |

W8/K64/S3 reached 402.477 us in one short screen, but was not better
consistently than K32/S5. K64/S4 and larger exceed the shared-memory limit.

The 132/136/140/144/148-program scan did not beat 139 robustly. In
particular, 148 was 1.44--1.71% worse in direction-reversed comparisons.
Keeping 139 programs leaves nine slots on the 148-SM Modal target for PDL
dependents and avoids a full-residency edge.

## Gates

- target output bitwise equal to the accepted root;
- eight batch-8 dense seeds: 8/8, bitwise;
- two batch-16 dense seeds: 2/2, bitwise;
- two captured graphs, 5,000 alternating replays each: stable and bitwise;
- official property suite: 17/17;
- leaderboard reconstruction grid: 15/15;
- commit-51e22d application validation: isolated 8/8,
  `fully_validated=true`;
- exact Python 3.13/Triton 3.7 online-like fresh-cache case9: pass;
- second Triton 3.7 environment fresh-cache case9: pass;
- KernelGuard default and strict: valid, zero matches,
  code hash `62e8c07bd7210db7`;
- decimal single-file size: pass.

Two validation runs executed concurrently with other full GPU jobs reported
only a speed failure at the unchanged `n=256` shape; all numerical checks and
final losses passed. The subsequent isolated run passed 8/8. The candidate
does not dispatch on any validation shape.

## Decision

This is a valid independent candidate and a useful post-compatibility
kernel result. It is not copied over the accepted root because the user
closed the project after winning the competition, and this exact SHA has
not completed a new online public+secret benchmark.

Artifacts:

- `build_current_case9_nonws_w8s5_root.py`;
- `screen_current_case9_nonws_tuning_root.py`;
- `build_current_case9_nonws_program_scan_root.py`;
- `gate_current_case9_nonws_w8s5_root.py`.
