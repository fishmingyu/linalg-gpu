# Browser demo

Choose Cholesky, Householder QR or the symmetric eigensolver in the algorithm
switcher. On the cover, raised tiles show where entries can be nonzero.
The flat grid marks structural zeros. Blue picks out the diagonal of each
triangular or diagonal factor. Tile height is schematic.

Each tutorial opens with five diagrams. Use the arrows to step through the
geometry, then choose a chapter in the contents. The chapter links include
the current algorithm, so you can bookmark a specific derivation, for example
[`?algorithm=qr#lesson-qr-3`](./?algorithm=qr#lesson-qr-3).

- In **Worked example**, select a formula or use the step arrows. The adjacent
  display shows the state after that line of the derivation. Small screens
  show one step at a time. The worked matrices use zero-based indices.
  Blue highlights the current entries. A dot marks an omitted entry.
  Standalone vectors and blocks appear at their own size, while in-place
  updates keep their row and column positions in the full matrix.
  Symbolic schedules and dispatcher records are labeled separately.
- In **Kernel explorer**, the five tabs follow one production kernel from
  its output tile to its synchronization rules. Select **Show all diagrams**
  to compare the matrix, thread ownership and data path. The links below
  the diagrams point to the definition, launch and dispatch sites.
- In **Benchmarks**, the GPU MODE snapshot and repository results have
  separate labels. The raw data link opens the case-level measurements.

## Rendering

The cover, diagrams and controls work without a build step. `factor-art.js`
draws the cover SVG. `matrix-states.js` supplies worked examples and
`kernel-microscopes.js` describes the source-backed kernel phases. The main
page layout is in `style.css` and the diagrams, derivations, simulator and
benchmark styles are in `lessons.css`.

Manrope and JetBrains Mono load from `demo/fonts/` under the SIL Open Font
License. MathJax 4 loads from the CDN when a mathematical section enters
view. The page keeps HTML and SVG text fallbacks if the CDN is unavailable.
The theme button stores the selected theme in this browser.

## Interpreting results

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

## Local preview

Serve from the repository root to include the checked-in results.

```sh
make serve
```

Open <http://localhost:8000/demo/>.

## GitHub Pages

Publish the repository root. The tutorial loads measurements from
`results/gb200/` and links to the sources in `qr/`, `eigh/` and `cholesky/`. The root [`index.html`](../index.html)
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
