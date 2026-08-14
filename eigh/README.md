# E3631 hybrid symmetric eigendecomposition

The production entrypoint is [`submission.py`](submission.py), a standalone shape-specialized CUDA/Triton artifact for batched real-symmetric FP32 eigendecomposition on NVIDIA GB200:

```python
custom_kernel(data) -> (Q, eigenvalues)
```

Eigenvalues are ascending and the columns of `Q` are the corresponding orthonormal eigenvectors.

## Production identity

- artifact: E3631 r1 + e3629 default-stream hybrid;
- SHA-256: `67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603`;
- size: 993,388 bytes;
- no auxiliary CUDA stream or graph-DAG implementation;
- GPU MODE B200 placement: **#4** for `zhongmingee` on
  [problem 775](https://www.gpumode.com/leaderboard/775?tab=rankings), verified
  on 2026-08-14;
- current-machine official correctness: 39/39;
- current-machine Full13: 13/13, 5.9834 ms mean geomean with leaderboard prewarm and a 20-repeat cap.

The previous root artifact was the E3156 checkpoint (`2b995d…`, about 6.67 ms locally). It is retained on `research-history`, not as the production entry.

## Composition

E3631 uses the serial r1 composed eigensolver as the robust general floor and retains measured-winning e3629 specialists:

| Input family | Selected family |
|---|---|
| n32 | r1 direct block solver |
| n176 | e3629 guarded native route |
| n352 | r1 fast route with residual repair |
| dense512 / rankdef512 | e3629 specialists and certificates |
| clustered512 | r1 H4 route, then serial floor |
| mixed512 / LAPACK-even512 | r1 serial composed route |
| dense1024 / geometric1024 | e3629 specialists and certificates |
| mixed1024 / nearrank1024 | r1 serial composed route |
| dense2048 | e3629 guarded large solver |

Eigh's primary external reference is teelaitila's GPU MODE problem-775
submission `877642`. The r1-style general floor partially references that
public solution; the retained E3629 specialists, default-stream hybridization,
dispatch, and repairs are repository additions. The public source record is
distributed through GPU MODE's KernelBot dataset under the June 9 Researcher
Reciprocity License. See
[`reports/E3631_R1_E3629_HYBRID_20260717.md`](reports/E3631_R1_E3629_HYBRID_20260717.md),
[`PROVENANCE.md`](../PROVENANCE.md), and
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).

## Environment and gates

From the repository root:

```sh
make setup
make eigh-smoke
python3 scripts/reproduce.py public --algorithm eigh
```

The self-contained evaluator-compatible harness is [`benchmarks/bench_eigh.py`](benchmarks/bench_eigh.py). Input generation and FP64 residual checking live in [`reference.py`](reference.py). Raw retained results are in [`../results/gb200/`](../results/gb200/).

The generated artifact is intentionally standalone. Its original two source inputs were not included in the imported snapshot, so this curated branch does not claim source-level regeneration of E3631. The exact artifact, hashes, tests and research snapshot are the available recovery boundary.
