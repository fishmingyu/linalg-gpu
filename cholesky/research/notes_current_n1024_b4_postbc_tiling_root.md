# Current n=1024,b=4 post-BC tiling audit

Date: 2026-07-29.

Production remains SHA-256
`00ef600fe6061bfa6b84830eb3446d012d850f2a96600719197c49fa4bf75293`.
The reported online 15-case geomean is 201 us.

## Ordinary-pipeline tiling closure

The exact current kernel, including the rank-48 validation overlay, was
screened with 144 persistent programs and warp specialization disabled.
Twenty alternating 4-GiB-cold rounds gave:

| K tile / stages | mean us | delta versus K64/s3 |
|---|---:|---:|
| K64/s3 | 172.086 | 0.000 |
| K32/s5 | 174.016 | -1.930 |
| K32/s6 | 175.294 | -3.208 |
| K32/s4 | 176.056 | -3.970 |
| K32/s3 | 195.104 | -23.018 |
| K64/s2 | 220.640 | -48.554 |
| K128/s1 | 252.213 | -80.126 |

Every configuration passed the property checker.  K64/s3 is therefore the
closed ordinary-pipeline fallback; further K/stage tuning is not a likely
source of gain.

## Warp-specialized recovery

A current-source canary changes only the persistent capability gate to true:

`candidate_current_n1024_b4_postbc_explicit_ws_root.py`

- SHA-256:
  `6c1e7d84ab577673069ca8f956c6fefb3c53c3be1b41b174d522954ee6c7001e`;
- size: 999,319 bytes;
- no forbidden execution-token byte;
- KernelGuard default and strict: valid, zero findings.

Thirty alternating 4-GiB-cold graph pairs:

| route | mean us | median us | best us |
|---|---:|---:|---:|
| non-WS K64/s3 | 172.206 | 172.736 | 170.880 |
| WS K32/s5 | 160.922 | 160.640 | 158.592 |

The current explicit-accumulator WS form recovers 11.284 us, or 6.553%, on
this benchmark case.  Applied to one of 15 cases at an online geomean of
201 us, the projected geomean is 200.094 us: about 0.906 us overall.

The artifact passed:

- official correctness 17/17;
- n1024 rank-48 training, all 12 steps;
- 1,000 graph replays with a valid final dense output;
- an emulated helper-missing import and fresh Triton 3.7 compile;
- resource gate: 164,092 B shared, 12 warps, TMEM128, 512 B scratch;
- generated TTGIR: ten `ttg.partition` attributes.

The helper-missing local emulation does not prove that Modal's exact
post-BC verifier accepts the artifact.  It remains an online compiler canary
and must not replace production before a real submission passes compilation,
all tests, and the benchmark.

## Remaining tiling conclusion

The meaningful n1024 tiling opportunity is compiler enablement of the
already-optimal WS K32/s5 shape, not another ordinary K/stage point.  The
144-program grid exactly matches the 4 x 36 main-wave tiles and keeps four
programs of safety below Modal's 148 SMs; increasing it is not worth
reintroducing the resident-barrier timeout risk.

Artifacts:

- `build_current_n1024_b4_postbc_ws_canary_root.py`
- `bench_current_n1024_b4_nonws_tiling_root.py`
- `results_current_n1024_b4_nonws_tiling20_root.txt`
- `results_current_n1024_b4_postbc_ws_paired30_root.txt`
- `results_current_n1024_b4_postbc_ws_official17_root.txt`
- `results_current_n1024_b4_postbc_ws_rank48_root.txt`
- `results_current_n1024_b4_postbc_ws_helpermissing_compile_root.txt`
- `results_current_n1024_b4_postbc_ws_kernelguard_default_root.json`
- `results_current_n1024_b4_postbc_ws_kernelguard_strict_root.json`
