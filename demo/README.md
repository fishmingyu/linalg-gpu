# Browser demo

The browser demo is a long-form technical tutorial for Cholesky, Householder
QR, and real-symmetric eigendecomposition. Each tutorial follows one causal
spine:

1. state the scientific conflict and the exact result contract;
2. expose `MATHEMATICAL TRUTH → ALGEBRAIC ESCAPE → PARALLEL FORM` in the
   opening viewport;
3. build a five-picture geometric explanation before introducing machine
   details;
4. derive the scalar, block, or spectral identities line by line while the
   same worked matrix changes underneath them;
5. inspect only two source-backed kernel cases that embody a decisive
   mathematical boundary; and
6. separate the production route and retained measurements from the teaching
   model.

The derivation is deliberately mathematics-first. It does not attach a GPU
launch card to every formula: identities with no physical launch stay as
identities, while narrow control dependencies and wide output work remain
visually distinct. Formula accents connect a symbol to the exact matrix region
it names. There is no standalone semantic-color legend to decode. MathJax 4
renders TeX as SVG for proper subscripts, fractions, radicals, aligned systems,
and block matrices; semantic-HTML fallbacks remain visible if the CDN is
unavailable.

Every derivation line also owns a worked state generated from the same 6×6
example. The card names the object *after that line*, shows zero-based row and
column indices, and updates its values instead of reusing the input matrix.
Tile schedules are labeled as symbolic states, while dispatcher features,
guards, routes, and certificates are explicitly rendered as data objects—not
fake matrices.

The two later kernel case studies are route-scoped and link to exact checked-in
launch sites. They show the literal kernel symbol, grid expression, CTA threads
or warps, launch-visible shared memory, owned tile, and the meaning of each
launch coordinate. Cholesky contrasts its pivot/panel spine with the trailing
update; QR contrasts a source-backed panel owner with its wide reconstruction;
Eigh contrasts dense-to-tridiagonal reduction with the independent-leaf and
rank-one-merge pipeline. Fused primitives keep the same source-backed owner and
are never presented as extra launches.

The work-grid cells are coordinate samples, not SMs, occupancy estimates, or a
fixed CTA count. One-dimensional samples use the source launch axis; matrix
updates use symbolic `(row_tile, column_tile)` coordinates. CTA strips show
representative warp IDs plus the source-backed total, rather than shrinking a
full lane inventory into unreadable labels. The demo contains no heuristic
B200 heatmap, fake floorplan, or inferred utilization level.

Instrument Serif, Manrope, and JetBrains Mono are served from `demo/fonts/`
under their upstream SIL Open Font License files. This keeps the editorial,
interface, and machine-fact typography stable across platforms; MathJax owns
mathematical typesetting separately.

Cholesky and QR include generated classical task graphs. Their schedules use
model units, never microseconds. The tile and DAG views explain dependency
grammar; they do not claim that each task is one physical production launch.
The production artifacts contain fused megakernels and specialized dispatch.

Eigh uses the conceptual `A → T → S → Q` phase decomposition. Equal phase
widths encode order only. The production artifact is a hybrid dispatcher, so
guarded shape- and structure-specific paths may bypass that conceptual route.

The page intentionally has no trace-import UI. Generated schedules are
dependency models. The checked-in GPU MODE snapshot presents the original
online placement, score, submission ID, and official case count separately
from repository benchmark JSON. For Cholesky, the local successor's rows keep
the official case indices and tuples but never replace the online 0.201531 ms
result with the local 0.2071 ms replay. A separate post-competition card says
that the successor was informed by ideas studied from other contestants'
solutions, shows the 6.79% / 5.38% controlled large-route A/B improvements,
and reports the 0.195673 ms local best with its non-comparability caveat.

Serve from the repository root so the page can load checked-in results:

```sh
make serve
```

Open <http://localhost:8000/demo/>.

## GitHub Pages

Publish the repository root, not `demo/` by itself. The tutorial deliberately
loads sibling checked-in evidence from `results/gb200/` and source excerpts
from `qr/`, `eigh/`, and `cholesky/`. The root [`index.html`](../index.html)
redirects to the tutorial, and [`.nojekyll`](../.nojekyll) keeps the deployment
as an exact static-file copy.

All runtime assets and data requests are document-relative, so a project site
such as `https://fishmingyu.github.io/linalg-gpu/` works under the repository
subpath; no domain-root `/assets` or `/results` assumption is required. The
[`pages.yml`](../.github/workflows/pages.yml) workflow validates the retained
evidence, packages only Git-tracked files, and deploys the static artifact. In
the repository settings, choose **Pages → Build and deployment → Source:
GitHub Actions**.

The public page links its MIT license and third-party notices from the footer.
QR visibly credits gau.nernst submission `844219`, while Eigh credits
teelaitila submission `877642`; both are described as partial references rather
than authorship claims over the complete repository implementations.
