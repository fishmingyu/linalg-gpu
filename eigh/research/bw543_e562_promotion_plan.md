# BW543 / E562 exact-prehash promotion plan

Apply only when `submission.py` SHA256 is
`6f335076cca9df1cd9c39d89b7b469a963cd61e077ad707a15c2317b5291fec8`.

The patch is route-local to `nearrank1024_qr_candidate`; certificate and
fallback code remain byte-for-byte unchanged.

```diff
     null = cholesky_fn(
         projector[:, :, :nullity].clone(), passes=1, ridge=1e-6
     )
-    null = cholesky_fn(projector @ null, passes=1, ridge=1e-7)
+    null = projector @ null
+    # The first CQR supplies a stable null-space frame.  After the second
+    # projector application, two FP32 polar/Newton steps restore its Gram
+    # error more cheaply than a second Gram/POTRF/TRSM CQR.  The unchanged
+    # outer certificate repairs the rare rows whose eigen residual remains
+    # unsafe.
+    for _ in range(2):
+        gram = null.mT @ null
+        gram.mul_(-0.5)
+        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
+        null = null @ gram
```

Reachability is only:

```text
custom_kernel n1024 route_flags&4
  -> _nearrank1024_eigh
  -> nearrank1024_qr_candidate
  -> second null-range orthogonalization
```

`_certify_eigh_output` is intentionally untouched.  Across actual, four
official rotations, and twelve extra seeds, the candidate main solver ran
exactly once per parent.  The existing certificate repaired 7/1020 rows
(0.686%) with six subset `torch.linalg.eigh` calls and made zero full-batch
fallback calls.  Those subset solves were inside the guarded timings/traces.

After applying, rerun actual 32-pair A/B, official39, four official rotations,
pytest/KernelGuard, and two leaderboard-prewarmed Full13 runs.  Preserve the
current certificate thresholds; weakening them is not part of this promotion.
