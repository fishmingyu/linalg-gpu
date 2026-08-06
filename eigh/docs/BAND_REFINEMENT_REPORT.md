# Band-aware refinement and BTF feasibility report

## Decision

Neither local Sylvester/Newton correction of the existing 10.6 ms coarse
solver nor block twisted factorization (BTF) with the current reliable
eigenvalue source can meet the direct-band promotion target.

## Why local Newton correction fails

The fast recursive solver is designed around spectral sign splits. On the
logical band input it returns a mostly near-orthogonal basis for many rows, but
the basis spans the wrong invariant subspaces:

- coarse relative Frobenius eigen residual: 0.080 to 0.366;
- minimum cosine of the lower-512 principal angles: `2.46e-6` to 0.073;
- gap-truncated Sylvester correction maximum magnitude: 56 to 1242;
- coarse maximum eigenvalue error: 1.23% to 25.8% of spectral radius.

Polar orthogonalization does not materially change the residual. Increasing
the sign/range schedule from the 11 ms baseline to 13–14 ms changes the first
failing residual only from roughly 6.66 to 6.25, while leaving no runtime for a
correction. This is outside a local Newton basin, not an under-iterated final
rotation.

## Why BTF does not close the current budget

On the current exact31 band state:

| phase | median |
|---|---:|
| band-to-tridiagonal chase | about 17.44 ms |
| tridiagonal eigensolve | about 3.05 ms |
| reliable eigenvalue-only path | about 20.49 ms |
| sparse reflector replay being replaced | about 1.72 ms |

BTF still needs shifted band factorizations, inverse vectors, cluster repair,
and orthogonalization after the 20.49 ms eigenvalue path. It cannot reach a
15 ms total. Using the 10.6 ms coarse spectrum instead is unsafe because its
errors are much larger than local eigenvalue gaps, so independent inverse
iterations can converge to duplicate or incorrect eigenvalues.

## Next mathematical target

The remaining BD&C opportunity is a true rank-32 block-secular merge. It must
solve the complete low-rank update at once and directly synthesize final
eigenvectors, avoiding the 32 sequential scalar-secular roots and rotations
that were previously measured over budget. A top-level arithmetic and memory
floor below roughly 8 ms is required before implementing the full hierarchy.
