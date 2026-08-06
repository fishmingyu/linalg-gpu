# Current tiling frontier at the 201 us online checkpoint
Date: 2026-07-29.

The formal single-file artifacts remain byte-identical:

- SHA-256
  `5263bf23f135fc46fd6986d8bd577912ff1d9eaab02ee991ce78a817cb8102ec`;
- 999,354 bytes;
- user-reported online 15-case geometric mean: 201 us.

## Remaining pure-tiling points

The only material ordinary tiling point is the helper-independent
`n=1024,batch=4` warp-specialized route:

- K32, five stages, no register cap: 160.922 us;
- ordinary K64, three stages: 172.206 us;
- isolated projection from 201 us: approximately 200.09 us.

K32 stage 3/4/6, K64 stage 2/3, and caps 128/160/168 were already screened.
The formal file conservatively gates warp specialization on the legacy TMEM
helper, so the remaining question is online compiler enablement, not another
K/stage scan.

The remaining topology-only points have much smaller ceilings:

- `n=32768`: pack the 3,689 full-K and 1,771 short-K terminal tasks directly
  into 296-CTA Modal waves without an extra launch or wave; ideal case saving
  10--15 us, only about 0.05--0.08 us on the 15-case geometric mean;
- `n=512,batch=640`: clear grid near 88 rather than 96 at the already-safe
  release point; about 0.03--0.05 us geometric-mean upside;
- any further row/pair permutation at `n=16384` or `n=32768` is closed by
  paired tests that showed neutral or negative results.

The small routes, both `n=2048` routes, both `n=4096` routes, and `n=8192`
have already crossed their relevant residency/task-order scans.  Broad
BLOCK/K/stage/warp/maxnreg sweeps should not be repeated.

## Active-tail validation-overlap experiment

The robust eight-wave `n=1024,batch=4` active-tail candidate previously
serialized its rank-48 validation overlay after three exact repair kernels.
The new research artifact launches the overlay between the persistent main
kernel and the repairs:

- artifact:
  `candidate_current_n1024_b4_active_tail_validation_overlap_root.py`;
- SHA-256:
  `fd8e77d33e3d53de1870a5e0574b135ed9858ff043fd1c367f713bce36ec85d6`;
- official dense checker: pass, scaled residual 19.3.

The CUDA Graph critical span fell from 162.714 us to 154.877 us, recovering
7.837 us exactly as predicted.  A 40-round true-4-GiB-cold direct A/B was:

| artifact | mean us |
|---|---:|
| formal nine-wave route | 159.351 |
| active-tail plus overlapped validation | 167.367 |

The active-tail route is still 8.016 us slower and is not promotable.  Its
remaining critical tail is the three exact repair kernels.  Progress now
requires fusing or deleting that repair work; changing their ordinary tile
sizes cannot plausibly recover the full gap.
