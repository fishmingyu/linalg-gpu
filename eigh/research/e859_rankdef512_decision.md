# E859 rankdef512 root/child CQR decision

## Measurement contract

- Frozen source: `/tmp/e859_d7692a21/submission.py`.
- SHA-256: `d7692a21bbeb176519fda85f82b2f7d9e6ea7223b4433315e9afefd5849016a8`.
- Device: physical GPU3, NVIDIA GB200, UUID
  `d48750bd-4fd9-e0cc-f722-20f4efab25bf`, 152 SMs.
- Default CUDA stream; start and finish process audits were clean.
- Scored shape: rankdef, batch 640, n512, condition 0, declared seed
  770003 (evaluator seed 770045).
- `submission.py` was not edited.

## Current hard profile

The parent median is 25.5954 ms.  The positive n384 subtree is 15.7184 ms,
with an 8.1226 ms root split, 2.3676 ms child split, 2.5410 ms leaf solve,
and 1.2513 ms final certificate.

The two root CQR192 calls are the largest fixed-shape dependency kernels:

| checkpoint | inclusive | parent perfect-delete bound | decision gate |
|---|---:|---:|---:|
| root CQR192-0 | 1.8413 ms | 1.7461 ms | pass |
| root CQR192-1 | 1.8329 ms | 1.8354 ms | pass |
| both | 3.6741 ms | 3.6136 ms | pass |
| child CQR96 | 0.4680 ms | 0.4468 ms | close (<0.75 ms) |

The CUDA profile explains why mechanical Triton-to-CUDA translation is not
the next move.  The two CQR192 calls are dominated by already-owned CUDA:
`rankdef_right_trsm192_block16_rows32` takes 2.2447 ms total and
`rankdef_potrf192_packed_shared_full_output` takes 1.2986 ms total.  Removing
an unnecessary numerical checkpoint has a larger bound than remapping the
small Triton/pointwise pieces around it.

Other perfect-delete bounds are root active-complete 1.4073 ms, root range
1.1148 ms, root sign 1.0981 ms, root merge/RR 0.8569 ms, and final positive
Rayleigh/top16 1.4408 ms.  The sign schedule is already the corrected quintic
schedule and was not retuned.  Child sign (0.4388 ms), child range
(0.3330 ms), child merge/RR (0.4944 ms), and CQR96 (0.4468 ms) are below the
required single-point gate.

## Rotation-first real deletions

Two candidates were tested independently.  In both, every range application,
normalization, complete complement, child/leaf solve, merge/RR, and final
certificate was retained.  Only one CQR192 call was removed.

### Delete checkpoint 0: GO

Deleting the CQR immediately after
`low_projector[:, :, :192].contiguous()` passed base plus six rotations.
All seven inputs preserved:

- the public checker and finite output;
- rankdef route flag 8 and one certificate call;
- exact n512 repair parity versus production.

The production/candidate exact-repair row counts were respectively
`0/0, 0/0, 1/1, 0/0, 1/1, 1/1, 0/0` over base, 17, 5907, 99173,
20260703, 271828, and 314159.

After the rotation gate, the base input gave:

| metric | production | candidate |
|---|---:|---:|
| 16-pair median | 25.4995 ms | 23.6376 ms |
| paired median saving | | **1.8538 ms** |
| candidate-faster pairs | | **16/16** |

One production sample had a 56.77 ms system outlier.  The paired median is
unchanged in character: the other paired savings lie between 1.783 and
1.969 ms.

This is a production candidate.  The exact source change is to remove only:

```python
low = _rankdef_cqr192(
    low, ridge=1.0e-6, gram_precision="high"
)
```

The subsequent `operator = low_projector @ low_projector`, two normalized
operator applications, and the later CQR192 checkpoint remain unchanged.

### Delete checkpoint 1: NO_GO

Deleting the later CQR after the two normalized `operator @ low`
applications fails the base guard-parity test.  Production performs no exact
n512 repair, while the candidate repairs all 640 matrices.  The final public
checker passes only because the certificate replaces the entire batch with
`torch.linalg.eigh`; this is a hard failure, not a valid speedup.  Rotation
testing and parent timing were therefore stopped.

## Final recommendation

Promote only the checkpoint-0 deletion to the integration agent and run the
full scored suite/geomean there.  Keep checkpoint 1 and CQR96.  Do not start a
mechanical CUDA rewrite on this branch: the measurable GB200 opportunity is
the 1.85 ms dependency deletion, while the retained CQR192 is already an
owned fixed-shape CUDA POTRF/TRSM pipeline and remains numerically necessary.

Artifacts:

- `research/e859_rankdef512_structure_profile.py`
- `results/e859_rankdef512_structure_profile_d7692a21.json`
- `results/e859_rankdef512_structure_profile_d7692a21.log`
- `research/e859_rankdef512_cqr192_rotation_gate.py`
- `results/e859_rankdef512_cqr192_rotation_gate_d7692a21.json`
