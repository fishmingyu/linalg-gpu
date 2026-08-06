# Research checkpoint

This directory contains thousands of local experiments. Git intentionally
tracks only the small set needed to explain and reproduce the final
checkpoint; all other files remain available in the working directory but
are ignored.

## Submit this

The formal root `submission.py` is the current compatibility checkpoint:

- SHA-256:
  `59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560`
- size: 999,456 bytes
- fresh Triton 3.7 correctness: 17/17
- commit-51e22d mini-training validation: 8/8
- fresh-cache benchmark reconstruction: 15/15
- KernelGuard default and strict: valid, zero findings
- online completion: accepted; leaderboard rank #1 (user-confirmed)

The prior `candidate_current_n16384_tail_lpt_group_snake_g16_root.py`
remains the exact SHA `00ef600f...`, whose reported online 15-case geometric
mean was approximately 201 microseconds. A newer online Triton verifier
rejected its warp-specialized case-9 history kernel with a missing
`ttg.partition` attribute. The root compatibility checkpoint routes the
three affected history reductions through the ordinary pipeline on Triton
3.7.0.

The local case-9 median changed from 445.344 to 477.376 microseconds in a
30-pair cold-L2 A/B. That projected the old 201-microsecond result to
approximately 202 microseconds. The final compatibility checkpoint later
completed online and the user confirmed leaderboard rank #1; its exact
per-shape timing is not stored here.

See `notes_case9_triton370_partition_fix_root.md` for the exact diagnosis and
gates. The four `results_current_sha00ef_profile_*` files preserve the
per-shape profile of the pre-fix checkpoint.

## Do not submit this

`candidate_compile_safe_rawk128_n128w1_root.py` is the fastest fully gated
local checkpoint:

- SHA-256:
  `8773226b6324fb17f9798c830fb58ff09f9abae28521aad55e201c43501b4d54`
- local 15-case mean geometric mean: 172.097 microseconds
- official correctness: 17/17
- mini-training validation: 8/8
- KernelGuard default and strict: valid, zero findings
- forced-148 n=4096 replay: 5,000/5,000

Despite those gates, the public and secret online benchmark ran into the
600-second limit. Relative to the accepted checkpoint, this candidate adds
a large n=2048,b=8 raw-K128 Gluon/TMEM implementation. The evidence points
to total online compiler/code-generation cost rather than the previously
fixed 152-program/148-SM resident-barrier deadlock. It is retained for
future compile-footprint reduction, not as a submission artifact.

The corresponding gate files are named
`results_compile_safe_rawk128_n128w1_*`. The `forced148` candidate is a
residency diagnostic only.

## Post-freeze case-9 retune

`candidate_current_case9_nonws_w8s5_root.py` is the final research-only
ordinary-pipeline retune:

- SHA-256:
  `c6ba01b431d93c60eb2f1d778d5c2c6dc4664f1a51f042a41e8388191252cfb7`
- size: 999,502 bytes
- scope: only `n=2048,batch>=8` history launch constexprs
- change: W4/S7 to W8/S5, with warp specialization still disabled
- pooled case-9 ratio: 0.951447, or 4.8553% faster locally
- projected 15-case improvement: about 0.61 microseconds

The candidate removes all packed/integrated history spills and passed
bitwise, multi-seed, long replay, 17/17, 8/8, 15/15, two Triton 3.7
fresh-cache environments, and both KernelGuard modes. It has not completed
a new public+secret online benchmark, so it must not replace the accepted
root file. `build_current_case9_nonws_w8s5_root.py` reproduces the exact
candidate; `notes_current_case9_nonws_w8s5_candidate_root.md` contains the
measurements and decision.

## Archived mathematical/kernel frontier

The project is closed on the accepted, user-confirmed #1 checkpoint. The
items below are retained only as a restart map; they are not active work and
none is eligible to replace the root submission.

The most concrete unfinished work-deleting direction is the n=4096
differential fifth wave:

1. retain adjacent packed-FP16 states `L3` and `L4`;
2. recover the fourth residual from `delta = L4 - L3`;
3. compute both next-residual corrections with one logical FP4 K256 MMA:
   `[L4, delta] @ [delta, L3].T`;
4. keep columns below block 20 on the exact path;
5. fuse quantization into the L4 epilogue so no standalone packed operand is
   materialized.

The checked math lives in:

- `oracle_n4096_fourfull_sparse_fifth_gpu1.py`
- `oracle_n4096_local_differential_wave_gpu1.py`
- `oracle_n4096_active_tail_fixed_fp8_root.py`
- `oracle_n4096_active_tail_hybrid_fp4_root.py`

`probe_n4096_differential_fp4_pack_root.py` validates the physical packed
layout. The standalone producer costs about 35.5 microseconds for batch 1,
so production viability depends on epilogue fusion. The Blackwell scale
refresh microbench shows dynamic-scale FP4 at roughly 67% of the FP16
arithmetic slope, leaving a real but modest end-to-end opportunity.

The other two long-horizon directions remain:

- fuse n=16384/32768 Schur correction in place and reuse resident history;
- remove global synchronization and intermediate materialization on
  high-batch routes.

Any future resumed candidate must again satisfy the 148-SM residency bound, remain
below 1,000,000 bytes, pass both KernelGuard modes, official 17/17,
validation 8/8, all 15 benchmark shapes, and an actual online completion
test.
