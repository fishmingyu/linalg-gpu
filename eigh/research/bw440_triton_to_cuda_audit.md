# BW440 Triton-to-CUDA audit

Scope: current large-row slow paths, excluding mixed1024 exact35 and the
already-closed large-row CQR association.  Percentages use the clean E432
parent times and the latest available phase ledgers.  All candidates obey the
single default CUDA queue.

| Current Triton work | Measured exposure | Parent share | Backend / limit | CUDA/B200 evidence | Decision |
|---|---:|---:|---|---|---|
| n512 sparse-WY replay | about 2.35 ms on mixed band51; 1.88 ms inclusive in dense2048 | 4.7% mixed512; 5.8% dense2048 | `tl.dot(tf32x3)`, latency/live-state limited; old n1024 NCU shows about 29% compute and memory utilization, 3.68 waves/SM | persistent CUDA WMMA x3 was 4.15 ms versus Triton 2.33 ms; parents regressed 2.8% and 9.0%. The later Triton C16/W2 retile is another 1.1% faster | closed |
| n256/n320 compact-WY replay | captured mixed512 calls total about 1.58 ms | about 3.1% mixed512 | tiled `tl.dot`; selected B32x64/4-warp schedule, MMAv5/TMEM already emitted where applicable | persistent Triton and precomputed-U variants regressed; explicit tcgen05 feasibility was only 0.47--0.52x; resource sweep found no 5% kernel winner | no raw CUDA opening |
| n352 symmetric sign square/update | 0.218 ms for 7 steps; 0.923 ms for 26 steps | 9.1% n352; 9.6% geometric1024 | upper-triangle `tl.dot`, already batch-saturated | persistent CUDA WMMA clusters cost 0.95--1.28 ms (7 steps) and 4.57--5.54 ms (26 steps), roughly 4--6x slower | closed |
| n512 compact symmetric update inside dense-to-band | dense-to-band totals about 2.56 ms in dense2048; first-panel kernel 0.099 ms in prior isolated profile | stage is 7.9% of dense2048 | 64x64 rank32 `tl.dot`; independent tiles, compiler-managed tensor staging | TMA descriptors regressed 16--55%. New raw CUDA/WMMA full-stage paired A/B: 4.030 to 4.688 ms, paired regression 0.386 ms; final band also drifted materially | closed |
| mixed1024 route/mask/scatters | route 0.194 ms; two scatters about 0.098 ms | below 0.36% combined | bandwidth/launch-bound Triton elementwise work | even deleting all of it misses a 0.5% parent gate | Amdahl no-go |
| n320 strict gather | about 0.087 ms | below 0.44% dense512 | specialized near-identity Triton gather | complete deletion cannot clear 0.5% | Amdahl no-go |

The only previously unclosed conversion with enough Amdahl headroom was the
n512 compact symmetric update.  `bw440_cuda_symmetric_update.py` implements a
direct NVRTC WMMA mapping on the actual dense2048 leaf shape `(32,512,512)`.
Twelve alternating cold-L2 stage pairs measured 4.030 ms for production and
4.688 ms for CUDA, with a paired median regression of 0.386 ms.  It therefore
failed the 2% stage gate and no parent A/B was justified.

Conclusion: there is no remaining current Triton kernel for which a mechanical
CUDA rewrite has evidence for at least 0.5% parent improvement.  The B200
opportunity is now in a different mathematical DAG or coarse producer/consumer
fusion with enough independent work between synchronizations, not in replacing
these `tl.dot` kernels one-for-one.
