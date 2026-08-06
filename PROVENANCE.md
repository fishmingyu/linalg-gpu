# Provenance and artifact identity

This document records code identity and derivation separately from performance claims. A passing benchmark does not by itself establish authorship or license compatibility.

| Module | Production SHA-256 | Imported source |
|---|---|---|
| QR | `9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a` | `fishmingyu/qrv2-gpu-mode` commit `527ec55cfffeed8eefa5e1500c80d00265e99721` |
| Eigh | `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603` | local `eigh-submission` commit `66a48a1`; E3631 hybrid |
| Cholesky | `59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560` | local `cholesky-submission` commit `cc430d9` |

## QR

The wide-panel Householder leaf kernels adapt gau.nernst's QR2 GPU MODE submission, identified in the source by the GPU MODE leaderboard URL. The current repository adds shape-specialized full-matrix kernels, recursive panel composition, terminal tails, compact-WY/Tensor-Core updates, conditioning dispatch and graph replay. Detailed boundaries are recorded in [`qr/README.md`](qr/README.md) and [`qr/ALGORITHM.md`](qr/ALGORITHM.md).

The leaderboard attribution does not itself state a source license. The original QR2 source URL and redistribution terms remain unresolved publication metadata; do not infer a license from public visibility.

## Eigh

The production artifact is E3631, a standalone default-stream hybrid assembled from a local `submit_r1` general floor and selected E3629 specialists. Its SHA-256 is `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603`. A fresh current-machine gate passed all 39 correctness cases and all 13 benchmark rows at a 5.9834 ms mean geomean.

The available reports identify the imported algorithm families and hashes but do not identify public URLs or authors for `submit_r1` / `submit_r2`. Those upstream identities and licenses remain an explicit publication blocker. Do not replace this statement with an inferred attribution.

## Cholesky

The production artifact is the repository's own accepted rank-#1 checkpoint according to the retained handoff. Experimental FP4 and post-freeze candidates live only on `research-history`; they are not production code.

## Research history

The initial snapshot commit `e76f9f5` and branch `research-history` retain the imported archives, candidate generators, experiment logs and raw research files removed from the curated main branch.
