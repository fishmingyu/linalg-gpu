# Curated Eigh reports

## Production reading path

1. [`E3631_R1_E3629_HYBRID_20260717.md`](E3631_R1_E3629_HYBRID_20260717.md)
   records the promoted hybrid, route composition, stream audit, and retained
   validation.
2. [`ALGORITHM_NOTES.md`](ALGORITHM_NOTES.md) connects the mathematical
   contract, the conventional three-phase Eigh model, and this artifact's
   shape-specialized routes.
3. [`../../PROVENANCE.md`](../../PROVENANCE.md) and
   [`../../THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) record source
   attribution, modification boundaries, and licensing terms.

## Historical but reusable notes

- [`OPTIMIZATION_PRINCIPLES.md`](OPTIMIZATION_PRINCIPLES.md) explains work
  reduction, fusion, dispatch, and certification. Its numerical profiles are
  historical measurements, not timings for E3631.
- [`LESSONS_LEARNED_20260711.md`](LESSONS_LEARNED_20260711.md) documents the
  earlier E3156 promotion discipline and failed directions. E3156 is no longer
  the production artifact.

The experiment-by-experiment evolution, imported-family review, and original
long-form transformation notes are preserved on `research-history`:

```sh
git show research-history:eigh/reports/REFERENCE_R1_R2_REVIEW_20260716.md
git show research-history:eigh/reports/CORE_TRANSFORMATIONS.md
```

Main keeps an English, artifact-centered reading path; the history branch is
the recovery boundary for earlier research context.
