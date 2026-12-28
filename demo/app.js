const SVG_NS = "http://www.w3.org/2000/svg";

const COLORS = {
  POTRF: "#7798ff",
  TRSM: "#a0adbf",
  SYRK: "#b4c9ff",
  GEMM: "#d4dce7",
  GEQRT: "#7798ff",
  TSQRT: "#a0adbf",
  LARFB: "#b4c9ff",
  SSRFB: "#d4dce7",
};

const KERNEL_COST = {
  POTRF: 7,
  TRSM: 4,
  SYRK: 5,
  GEMM: 6,
  GEQRT: 7,
  TSQRT: 5,
  LARFB: 4,
  SSRFB: 6,
};

const ROUTES = {
  cholesky: {
    domain: "SPD",
    cases: "15 shapes",
    result: "0.2071 ms",
    evidence: "local-compatible",
    artifactBoundary: "LOCAL SUCCESSOR ARTIFACT",
    artifactSize: "1,091,590 B",
    leaderboard: {
      rank: 1,
      problemId: 776,
      challenge: "Cholesky",
      account: "zhongmingee",
      scoreMs: 0.2015311576338281,
      submissionId: 923166,
      lineCount: 11103,
      benchmarkCount: 15,
      verified: "2026-08-14",
      url: "https://www.gpumode.com/leaderboard/776?tab=rankings",
    },
    postCompetition: {
      localBestMs: 0.19567297538512202,
      routes: [
        {
          size: "n=16384",
          beforeUs: 968.273,
          afterUs: 902.499,
          speedupPct: 6.79,
        },
        {
          size: "n=32768",
          beforeUs: 2720.93,
          afterUs: 2574.465,
          speedupPct: 5.38,
        },
      ],
    },
    problemTitle: "SPD triangular factorization",
    problemIntro:
      "Factor a real symmetric positive-definite matrix into its unique lower-triangular square root.",
    equation: "A = LL<sup>T</sup>",
    contract:
      "Positive definiteness—not symmetry alone—guarantees positive pivots and a unique factor with a positive diagonal.",
    specs: [
      ["Input", "A ∈ ℝ^(b×n×n), CUDA fp32"],
      ["Domain", "A = Aᵀ and xᵀAx > 0 for every x ≠ 0"],
      ["Output", "L lower triangular; diag(L) > 0"],
      ["Checks", "reconstruction · finite values · zero upper triangle"],
      ["Public set", "15 rows · n = 32 … 32768"],
    ],
    pipeline: [
      {
        label: "01",
        title: "Shape dispatch",
        detail: "The fixed (batch, n) pair selects a specialized implementation family.",
        color: "#b4c9ff",
      },
      {
        label: "02",
        title: "Small-matrix leaves",
        detail: "Persistent register/shared-memory paths remove launch and indexing overhead.",
        color: "#a0adbf",
      },
      {
        label: "03",
        title: "Causal panels",
        detail: "Large routes compress prior panels and use guarded mixed-precision updates.",
        color: "#d4dce7",
      },
      {
        label: "04",
        title: "Contract gates",
        detail: "Reconstruction, triangular structure, finiteness, and positive diagonal remain authoritative.",
        color: "#7798ff",
      },
    ],
    hash: "8af90018954e05509b8025d4b1b2e14c1df2620abd576377962adf979cebe45b",
    summary:
      "The post-competition local successor is a fused Triton/CUDA portfolio. Its large routes were reworked using ideas studied from other contestants' solutions, alongside retained schedules and generated CUDA.",
    caveat:
      "POTRF/TRSM/SYRK/GEMM is a teaching projection. Production fuses several boundaries, so a colored tile is not necessarily one physical launch.",
    links: [
      ["artifact", "../cholesky/submission.py"],
      ["technical report", "../cholesky/reports/TECHNICAL_REPORT.md"],
      ["math", "../docs/algorithms/cholesky.md"],
      ["attribution", "../THIRD_PARTY_NOTICES.md"],
    ],
  },
  qr: {
    domain: "Square QR2",
    cases: "12 shapes",
    result: "0.9519 ms",
    evidence: "evaluator-compatible",
    artifactBoundary: "RETAINED ARTIFACT",
    artifactSize: "307,700 B",
    leaderboard: {
      rank: 4,
      problemId: 774,
      challenge: "QR v2",
      account: "zhongmingee",
      scoreMs: 1.438939113050809,
      submissionId: 845164,
      lineCount: 25793,
      benchmarkCount: 12,
      verified: "2026-08-14",
      url: "https://www.gpumode.com/leaderboard/774?tab=rankings",
    },
    problemTitle: "Compact Householder QR",
    problemIntro:
      "Compute a stable orthogonal–triangular factorization without eagerly materializing Q.",
    equation: "A = QR,&nbsp;&nbsp; Q<sup>T</sup>Q = I",
    contract:
      "The interface returns LAPACK-style compact Householder storage: R in the upper triangle, reflector tails below it, and one τ per reflector.",
    specs: [
      ["Input", "A ∈ ℝ^(b×n×n), CUDA fp32"],
      ["Representation", "compact (H, τ); Q reconstructed by the checker"],
      ["Output", "R upper triangular; reflector tails below diagonal"],
      ["Checks", "FP64 reconstruction · orthogonality"],
      ["Public set", "12 rows · n = 32 … 4096"],
    ],
    pipeline: [
      {
        label: "01",
        title: "Shape dispatch",
        detail: "Small full-matrix leaves, blocked panels, or a guarded large-shape route.",
        color: "#b4c9ff",
      },
      {
        label: "02",
        title: "Householder panel",
        detail: "Reflectors are generated on the serial panel dependency chain.",
        color: "#a0adbf",
      },
      {
        label: "03",
        title: "Compact-WY update",
        detail: "Grouped reflectors turn the wide trailing update into Tensor-Core-shaped work.",
        color: "#d4dce7",
      },
      {
        label: "04",
        title: "Compact output",
        detail: "Write H and τ; reconstruct Q only for correctness or downstream use.",
        color: "#7798ff",
      },
    ],
    hash: "9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a",
    summary:
      "QR's primary external reference is gau.nernst's submission 844219. This implementation partially adapts its wide-panel Householder design, then adds shape-specialized leaves, recursive panels, compact-WY updates, and a guarded CholeskyQR route.",
    caveat:
      "Four PLASMA-style tile tasks explain the dependency shape. Full-matrix megakernels, graph replay, and fused production updates change physical launch boundaries.",
    links: [
      ["artifact", "../qr/submission.py"],
      ["algorithm", "../qr/ALGORITHM.md"],
      ["math", "../docs/algorithms/qr.md"],
      ["attribution", "../THIRD_PARTY_NOTICES.md"],
    ],
  },
  eigh: {
    domain: "A = Aᵀ",
    cases: "13 rows",
    result: "5.9834 ms",
    evidence: "evaluator-compatible",
    artifactBoundary: "RETAINED ARTIFACT",
    artifactSize: "993,388 B",
    leaderboard: {
      rank: 4,
      problemId: 775,
      challenge: "Symmetric Eigh",
      account: "zhongmingee",
      scoreMs: 6.9164725933168174,
      submissionId: 877085,
      lineCount: 3966,
      benchmarkCount: 13,
      verified: "2026-08-14",
      url: "https://www.gpumode.com/leaderboard/775?tab=rankings",
    },
    problemTitle: "Real-symmetric eigendecomposition",
    problemIntro:
      "Return an orthonormal eigenbasis and ascending eigenvalues for a batch of real-symmetric matrices.",
    equation: "AQ = QΛ,&nbsp;&nbsp; Q<sup>T</sup>Q = I",
    contract:
      "Eigenvector signs are not unique, and clustered eigenspaces may rotate. Correctness is therefore defined by invariants, not elementwise equality.",
    specs: [
      ["Input", "A ∈ ℝ^(b×n×n), A = Aᵀ, CUDA fp32"],
      ["Output", "Q column eigenvectors; λ ascending"],
      ["Residual", "‖AQ − Q diag(λ)‖"],
      ["Orthogonality", "‖QᵀQ − I‖"],
      ["Public set", "13 rows · n = 32 … 2048 · 39/39 checks"],
    ],
    pipeline: [
      {
        label: "01",
        title: "Shape-specific route probe",
        detail: "Retained n=512 and n=1024 shapes use different device summaries and batch-level heuristics.",
        color: "#b4c9ff",
      },
      {
        label: "02",
        title: "General eigensolver path",
        detail: "Inputs outside a retained shortcut's guard use the general reduction–solve–back-transform route.",
        color: "#a0adbf",
      },
      {
        label: "03",
        title: "Guarded shortcuts",
        detail: "Shape- and profile-specific branches remove work only in their admitted input domain.",
        color: "#d4dce7",
      },
      {
        label: "04",
        title: "Route-specific safety",
        detail: "Some specialist paths repair or replace risky matrices; the public checker remains authoritative.",
        color: "#7798ff",
      },
    ],
    hash: "67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603",
    summary:
      "Eigh's primary external reference is teelaitila's submission 877642. The r1-style general floor partially references it; the retained hybrid adds E3629 specialists, guarded shortcuts, and route-specific repair or fallback.",
    caveat:
      "Eigh is not tiled elimination. Time shares for reduction, the structured eigensolve, and back-transform require explicit phase instrumentation.",
    links: [
      ["artifact", "../eigh/submission.py"],
      ["route report", "../eigh/reports/E3631_R1_E3629_HYBRID_20260717.md"],
      ["math", "../docs/algorithms/eigh.md"],
      ["attribution", "../THIRD_PARTY_NOTICES.md"],
    ],
  },
};

const TUTORIALS = {
  cholesky: {
    question: "Which parts of Cholesky can run in parallel?",
    framing: [
      {
        title: "Compute the pivot",
        detail: "Subtract the contributions from earlier columns. The positive square root of what remains gives the next diagonal entry.",
        math: "§ell_{jj}=§sqrt{a_{jj}-§sum_{k§lt j}§ell_{jk}^{2}}",
      },
      {
        title: "Solve a block of columns",
        detail: "Use the diagonal block to solve for the panel below it. Subtract the panel product from the remaining matrix.",
        math: "S=A_{11}-L_{10}L_{10}^{§mathsf T}",
      },
      {
        title: "Update independent tiles",
        detail: "Each tile needs the solved panel but writes to its own part of the matrix. The GPU can update these tiles together.",
        math: "§text{pivot}§to§text{panel}§to§{S_{ij}§}_{i§ge j}",
      },
    ],
    invariants: [
      "A is real, symmetric, and positive definite.",
      "L is lower triangular with a strictly positive diagonal.",
      "Correctness means reconstruction, structure, and finite values—not merely fast execution.",
    ],
    notation: [
      ["A", "input SPD matrix"],
      ["L", "lower-triangular factor"],
      ["j", "current pivot column"],
      ["S", "trailing Schur complement"],
      ["b", "panel / tile width"],
      ["R", "current reconstruction residual"],
      ["𝒬(·)", "panel quantization operator"],
    ],
    chapters: [
      {
        short: "The triangular sum",
        title: "Solve one column at a time",
        lead: "Each entry of A is a dot product of two rows of L. In this 6 × 6 example, follow column 2 from its diagonal pivot to the entries below it.",
        body: [
          "Because L is lower triangular, row i contains nonzeros only through column i. In the product LLᵀ, entry (i,j) therefore receives contributions only from columns k ≤ min(i,j). This is the source of the algorithm’s left-to-right causality.",
          "Assume columns 0,…,j−1 are already known. For the diagonal entry (j,j), every term except lⱼⱼ is known. Positive definiteness makes the remaining radicand positive. Once lⱼⱼ is available, all entries below it can be obtained by division.",
        ],
        derivation: [
          [
            "a<sub>ij</sub> = (LL<sup>T</sup>)<sub>ij</sub> = ∑<sub>k=0</sub><sup>min(i,j)</sup> l<sub>ik</sub>l<sub>jk</sub>",
            "Take the dot product of rows i and j. The highlighted entry is in row 4, column 2, counting from zero.",
          ],
          [
            "a<sub>jj</sub> = ∑<sub>k&lt;j</sub> l<sub>jk</sub><sup>2</sup> + l<sub>jj</sub><sup>2</sup>",
            "Separate the completed columns from the unknown pivot. The first two entries in row 2 are both 1.",
          ],
          [
            "l<sub>jj</sub> = √(a<sub>jj</sub> − ∑<sub>k&lt;j</sub> l<sub>jk</sub><sup>2</sup>)",
            "For row 2, subtract 1² + 1² from 11. The positive root gives a pivot of 3.",
          ],
          [
            "l<sub>ij</sub> = (a<sub>ij</sub> − ∑<sub>k&lt;j</sub> l<sub>ik</sub>l<sub>jk</sub>) / l<sub>jj</sub>, &nbsp; i&gt;j",
            "For row 4, the earlier columns contribute 1. Subtract this from 4 and divide by 3 to get 1.",
          ],
        ],
        resultTitle: "Dependency exposed",
        result:
          "Column j cannot be computed before columns 0,…,j−1, but all rows i>j inside the newly opened column are mutually parallel once lⱼⱼ is known.",
      },
      {
        short: "Block factorization",
        title: "Factor a block of columns",
        lead: "Replace a single pivot with a small square block. The same recurrence now updates the rest of the matrix using a matrix product.",
        body: [
          "Partition A after a panel of width b, and give L the matching lower-triangular partition. Multiplying the blocks yields three independent identities. Solving those identities in order produces the classical blocked algorithm.",
          "The trailing matrix S is not an approximation. It is exactly the part of A that remains unexplained after the first block column of L has been accounted for. Since a Schur complement of an SPD matrix is SPD, the same argument can be applied recursively.",
        ],
        derivation: [
          [
            "A = [ A<sub>00</sub> &nbsp; A<sub>10</sub><sup>T</sup> ; A<sub>10</sub> &nbsp; A<sub>11</sub> ], &nbsp; L = [ L<sub>00</sub> &nbsp; 0 ; L<sub>10</sub> &nbsp; L<sub>11</sub> ]",
            "Split processed and unprocessed variables at the same boundary.",
          ],
          [
            "A<sub>00</sub> = L<sub>00</sub>L<sub>00</sub><sup>T</sup>",
            "Factor the small diagonal block to get L₀₀.",
          ],
          [
            "A<sub>10</sub> = L<sub>10</sub>L<sub>00</sub><sup>T</sup> &nbsp; ⇒ &nbsp; L<sub>10</sub> = A<sub>10</sub>L<sub>00</sub><sup>−T</sup>",
            "The panel below the pivot is a right-side triangular solve.",
          ],
          [
            "S = A<sub>11</sub> − L<sub>10</sub>L<sub>10</sub><sup>T</sup> = L<sub>11</sub>L<sub>11</sub><sup>T</sup>",
            "Remove the rank-b contribution of the new block column; recurse on S.",
          ],
        ],
        flow: [
          ["POTRF", "Factor A₀₀", "small, latency-sensitive diagonal work"],
          ["TRSM", "Solve for L₁₀", "opens the current block column"],
          ["SYRK", "Form S", "large symmetric rank-b update"],
          ["RECURSE", "Factor S", "same invariant on a smaller SPD matrix"],
        ],
        resultTitle: "Why blocking matters",
        result:
          "The scalar O(n³) dot products become large SYRK/GEMM updates with high arithmetic intensity, while only the narrow panel remains latency-sensitive.",
      },
      {
        short: "GPU scheduling",
        title: "Which tiles can run together?",
        lead: "Follow one diagonal tile through the factorization. Its dependencies tell us which operations must wait and which ones can run in parallel.",
        body: [
          "At step k, POTRF owns the diagonal tile (k,k). The TRSM tasks below it depend on that pivot but not on one another. Their completion exposes a two-dimensional frontier of trailing updates: SYRK on diagonal tiles and GEMM on off-diagonal tiles.",
          "A fully serialized implementation waits for every trailing update before starting panel k+1. Lookahead needs only the updates that feed the next diagonal and panel tiles. Those critical updates can be prioritized while unrelated work remains in other streams.",
        ],
        derivation: [
          [
            "L<sub>kk</sub> ← chol(A<sub>kk</sub>)",
            "POTRF is on the critical path because every task in block column k needs this tile.",
          ],
          [
            "L<sub>ik</sub> ← A<sub>ik</sub>L<sub>kk</sub><sup>−T</sup>, &nbsp; i&gt;k",
            "For i>k, TRSM tasks share the pivot but write disjoint output tiles, so the column fans out.",
          ],
          [
            "A<sub>ii</sub> ← A<sub>ii</sub> − L<sub>ik</sub>L<sub>ik</sub><sup>T</sup>",
            "SYRK preserves symmetry on a diagonal trailing tile.",
          ],
          [
            "A<sub>ij</sub> ← A<sub>ij</sub> − L<sub>ik</sub>L<sub>jk</sub><sup>T</sup>, &nbsp; i&gt;j&gt;k",
            "For trailing lower tiles k<j<i, GEMM updates distinct outputs; this is the wide parallel frontier.",
          ],
        ],
        flow: [
          ["CRITICAL", "POTRF(k,k)", "one diagonal tile"],
          ["FAN-OUT", "TRSM(i,k)", "one task per lower tile"],
          ["FRONTIER", "SYRK + GEMM", "many independent trailing tiles"],
          ["LOOKAHEAD", "prioritize k+1", "overlap next panel with old updates"],
        ],
        resultTitle: "Reading the task graph",
        result:
          "A node in the task graph is a mathematical dependency, not necessarily a physical kernel launch. Production code may fuse several nodes without changing the partial order.",
      },
      {
        short: "Reusing an inverse",
        title: "Reuse a small triangular inverse",
        lead: "Many tiles share the same diagonal block. Inverting that block once lets every tile use a fast matrix multiplication.",
        body: [
          "For fixed block sizes such as 32, 64, or 128, the diagonal factor is small enough for a specialized on-chip inverse. The inverse is never formed for the full matrix; only the current triangular block is inverted.",
          "This changes the implementation shape, not the factorization. The same L₁₀ is computed, but its dominant work becomes a dense multiply that maps cleanly to Tensor Core tiles. The stability obligation remains tied to the triangular block and the final residual gate.",
        ],
        derivation: [
          [
            "L<sub>10</sub>L<sub>00</sub><sup>T</sup> = A<sub>10</sub>",
            "This is the block equation obtained above.",
          ],
          [
            "U = L<sub>00</sub><sup>−1</sup> &nbsp; ⇒ &nbsp; L<sub>00</sub><sup>−T</sup> = U<sup>T</sup>",
            "Compute one inverse of the small lower-triangular pivot block.",
          ],
          [
            "L<sub>10</sub> = A<sub>10</sub>U<sup>T</sup>",
            "Every row block now uses the same right operand in a GEMM-shaped operation.",
          ],
          [
            "S = A<sub>11</sub> − (A<sub>10</sub>U<sup>T</sup>)(A<sub>10</sub>U<sup>T</sup>)<sup>T</sup>",
            "The Schur update remains the exact block recurrence; only its realization changed.",
          ],
        ],
        resultTitle: "Engineering boundary",
        result:
          "Use the inverse only on the small diagonal block. Check the reconstruction afterward because inversion can amplify rounding errors.",
      },
      {
        short: "Newton updates",
        title: "Correct many entries in one pass",
        lead: "Start with an estimate of L. Measure how much of A is still missing, update many entries at once and check the error again.",
        body: [
          "Linearizing LLᵀ around the current iterate gives a Sylvester-like correction equation. Solving that equation exactly would reintroduce triangular dependencies, so the kernel uses a diagonal approximation based on the current pivot lⱼⱼ.",
          "Because later columns have less reliable context, the correction is damped as a function of normalized column position j/n. The coefficients are fitted, but the mathematical acceptance rule is not: the final reconstruction residual decides whether this route is valid.",
        ],
        derivation: [
          [
            "F(L) = LL<sup>T</sup> − A, &nbsp; R<sup>(t)</sup> = A − L<sup>(t)</sup>L<sup>(t)</sup><sup>T</sup>",
            "Measure the part of A not yet explained by the current iterate.",
          ],
          [
            "d(LL<sup>T</sup>) = dL·L<sup>T</sup> + L·dL<sup>T</sup>",
            "This is the first-order change of the product; the quadratic term dL·dLᵀ is omitted in a Newton linearization.",
          ],
          [
            "Δl<sub>ij</sub> ≈ R<sub>ij</sub> / l<sub>jj</sub>",
            "Use the local diagonal as an inexpensive approximation to the coupled triangular Jacobian.",
          ],
          [
            "l<sub>ij</sub><sup>(t+1)</sup> = l<sub>ij</sub><sup>(t)</sup> + α<sub>t</sub>(j/n) · R<sub>ij</sub><sup>(t)</sup> / l<sub>jj</sub><sup>(t)</sup>",
            "A fitted damping curve limits overshoot; a new residual is formed after each wave.",
          ],
        ],
        resultTitle: "Check the corrected factor",
        result:
          "Damping coefficients are performance-tuned route parameters. Verify reconstruction, positive diagonal entries, finite values and zeros above the diagonal.",
      },
      {
        short: "Mixed precision",
        title: "Where can we use lower precision?",
        lead: "An early panel has many chances for its errors to be corrected. Errors near the current pivot affect the next step immediately.",
        body: [
          "After p panels, collect their quantized contributions in a history matrix H⁽ᵖ⁾. The next panel is factored from the residual S⁽ᵖ⁾. Recomputing S at every boundary creates feedback: old quantization errors appear in the measured residual and can be corrected by later panels.",
          "That causal asymmetry motivates an error-age precision schedule. Old panels may use FP4, recent panels FP8, while the current panel, pivots, accumulators, and returned L stay at higher precision. This is a production portfolio, not a claim that one low-precision formula works for every SPD matrix.",
        ],
        derivation: [
          [
            "H<sup>(p)</sup> = ∑<sub>k&lt;p</sub> Q(L<sub>k</sub>)Q(L<sub>k</sub>)<sup>T</sup>",
            "Accumulate the reconstructed effect of already accepted, possibly quantized panel blocks.",
          ],
          [
            "S<sup>(p)</sup> = A<sup>(p)</sup> − H<sup>(p)</sup>",
            "Remeasure the unexplained matrix at a causal boundary before opening the next panel.",
          ],
          [
            "E<sup>(p)</sup> = A − L<sup>(p)</sup>L<sup>(p)T</sup>",
            "Quantization error from old panels becomes visible in a later residual instead of remaining silently frozen.",
          ],
          [
            "accept ⇔ finite(L) ∧ diag(L)&gt;0 ∧ triu(L,1)=0 ∧ ‖A−LL<sup>T</sup>‖/‖A‖ ≤ ε",
            "The route may be aggressive internally; the external contract stays explicit and high precision.",
          ],
        ],
        flow: [
          ["OLD", "FP4 history", "many future corrections remain"],
          ["RECENT", "FP8 history", "fewer correction opportunities"],
          ["CURRENT", "high precision", "pivot error propagates immediately"],
          ["GATE", "residual + structure", "accept, repair, or fall back"],
        ],
        resultTitle: "Production principle",
        result:
          "Keep the pivot and the returned factor at high precision. A lower-precision history is useful only when the final factor passes the reconstruction and structure checks.",
      },
    ],
  },
  qr: {
    question: "How can the GPU combine successive reflections?",
    framing: [
      {
        title: "Reflect one column",
        detail: "Reflect the active column onto an axis. The next reflection depends on the updated column.",
        math: "H_jx_j=§alpha_je_1,§qquad H_j^{§mathsf T}H_j=I",
      },
      {
        title: "Group the reflections",
        detail: "Store their directions in V and their interactions in a small triangular matrix T. Together they encode the ordered product.",
        math: "Q_p=H_0H_1§cdots H_{b-1}=I-VTV^{§mathsf T}",
      },
      {
        title: "Update the remaining columns",
        detail: "Each column of C receives the same transformation. Two large matrix multiplications project and apply the correction.",
        math: "C§leftarrow C-V[T^{§mathsf T}(V^{§mathsf T}C)]",
      },
    ],
    invariants: [
      "Q is orthogonal, so it preserves lengths and conditioning under multiplication.",
      "R is upper triangular; compact output stores reflector tails and τ instead of dense Q.",
      "Correctness is FP64 reconstruction plus orthogonality, not elementwise equality to another QR.",
    ],
    notation: [
      ["x", "active column segment"],
      ["v, τ", "one Householder reflector"],
      ["V, T", "compact-WY panel factors"],
      ["C", "trailing matrix"],
      ["b", "panel width"],
      ["R", "upper-triangular factor"],
    ],
    chapters: [
      {
        short: "One reflector",
        title: "Clear the entries below the diagonal",
        lead: "Reflect the active column onto the first coordinate axis. Only its first entry survives, and the length stays the same.",
        body: [
          "A Householder reflector mirrors vectors across the hyperplane normal to v. Its rank-one form is cheap to store and apply. We choose the target αe₁ with |α|=‖x‖₂, so the reflected vector has zeros below its first entry.",
          "The implementation first forms a stable raw chord u=x−βe₁, then normalizes it by u₁ so the packed reflector has v₁=1. Its τ must be rescaled with v. The opposite-sign β avoids cancellation; when the active tail is already zero, the source writes τ=0 and leaves the column unchanged.",
        ],
        derivation: [
          [
            "β = −copysign(‖x‖<sub>2</sub>,x<sub>1</sub>), &nbsp; u=x−βe<sub>1</sub>",
            "The opposite-sign target makes the raw chord's first entry large instead of subtracting nearly equal numbers.",
          ],
          [
            "v=u/u<sub>1</sub>, &nbsp; v<sub>1</sub>=1",
            "Compact storage omits that leading one and writes only the reflector tail below the diagonal.",
          ],
          [
            "τ = 2/(v<sup>T</sup>v) = (β−x<sub>1</sub>)/β, &nbsp; H=I−τvv<sup>T</sup>",
            "Rescaling u into v changes τ. This is the normalized convention used by the compact output and panel kernels.",
          ],
          [
            "Hx=βe<sub>1</sub>, &nbsp; H<sup>T</sup>H=I",
            "The active tail is annihilated and the 2-norm is preserved because τvᵀv=2.",
          ],
        ],
        resultTitle: "One step of QR",
        result:
          "Apply Hⱼ from the left to rows j:n. Column j becomes triangular, and later columns remain a dense trailing matrix that can be updated in parallel.",
      },
      {
        short: "Compact storage",
        title: "Store the reflections that define Q",
        lead: "Each reflection acts on the previous result. Store its direction and scale so we can reconstruct Q only when needed.",
        body: [
          "After n steps, the transformed matrix is R = Hₙ₋₁⋯H₁H₀A. Since each reflector is symmetric and orthogonal, Q is the reverse product H₀H₁⋯Hₙ₋₁. Sign choices can differ between valid factorizations, so the invariant is A=QR rather than elementwise agreement.",
          "LAPACK-style compact storage overwrites the upper triangle with R, writes v₂: below each diagonal with the leading v₁=1 implicit, and stores one τ value separately. Dense Q is reconstructed only when a consumer needs it.",
        ],
        derivation: [
          [
            "R = H<sub>n−1</sub>⋯H<sub>1</sub>H<sub>0</sub>A",
            "Each new reflector acts on a smaller suffix and eliminates one more column tail.",
          ],
          [
            "Q = H<sub>0</sub>H<sub>1</sub>⋯H<sub>n−1</sub>",
            "Because Hⱼᵀ=Hⱼ and Hⱼ⁻¹=Hⱼ, reversing the transformation chain gives A=QR.",
          ],
          [
            "Q<sup>T</sup>Q = H<sub>n−1</sub>⋯H<sub>0</sub>H<sub>0</sub>⋯H<sub>n−1</sub> = I",
            "Adjacent reflector pairs cancel; orthogonality is inherited by the whole product.",
          ],
          [
            "storage(Â) = upper(R) + strict-lower({v<sub>j</sub>}), &nbsp; plus τ",
            "The strict lower triangle stores only vⱼ's tail; its leading one is implicit and τⱼ lives in a separate vector.",
          ],
        ],
        resultTitle: "Where the serial work lives",
        result:
          "Generating vⱼ requires the updated column j, so reflectors inside a panel form a dependency chain. Applying a finished reflector to many trailing columns is parallel.",
      },
      {
        short: "Blocked QR",
        title: "Apply a whole panel at once",
        lead: "Group b reflectors into a panel. Compact WY lets us apply the entire panel to the remaining columns using matrix multiplication.",
        body: [
          "V stores the b Householder vectors in its columns. T is a small upper-triangular coupling matrix that records their order; it is not generally diagonal because Householder reflectors do not commute.",
          "Each new reflector creates one diagonal τⱼ and one cross-coupling column in T. Once V and T are complete, QR applies Qₚᵀ without forming it. The mathematical page uses upper T; the submission stores the apply-oriented T_apply=Tᵀ and therefore evaluates T_apply(VᵀC) directly.",
        ],
        derivation: [
          [
            "Q<sub>p</sub> = H<sub>0</sub>H<sub>1</sub>⋯H<sub>b−1</sub> = I − VTV<sup>T</sup>",
            "Compact WY is an exact representation of the ordered reflector product.",
          ],
          [
            "T<sub>jj</sub>=τ<sub>j</sub>, &nbsp; T<sub>0:j,j</sub>=−τ<sub>j</sub>T<sub>0:j,0:j</sub>(V<sub>:,0:j</sub><sup>T</sup>v<sub>j</sub>)",
            "The recurrence is forced by the reflector order. It is the missing reason T carries cross terms instead of only τ on its diagonal.",
          ],
          [
            "W = T<sup>T</sup>(V<sup>T</sup>C)",
            "Project the wide trailing block, then apply the small b×b ordered coupling. Source calls the stored transpose T_apply.",
          ],
          [
            "C ← C − VW",
            "Lift the coupled correction back to matrix space. No dense Qₚ or Qₚᵀ is formed.",
          ],
        ],
        derivationLabel: "Applying the panel",
        flow: [
          ["PANEL", "build V and T", "causal, narrow work"],
          ["PROJECT", "W=VᵀC", "library matmul · Tensor-Core-eligible"],
          ["COUPLE", "W=TᵀW", "small b×b matrix multiply"],
          ["UPDATE", "C=C−VW", "library matmul · Tensor-Core-eligible"],
        ],
        resultTitle: "The central GPU tradeoff",
        result:
          "A wider panel improves trailing-update efficiency but lengthens the serial reflector chain and grows local state. Panel width balances those two costs.",
      },
      {
        short: "Recursive panels",
        title: "Build a panel from smaller panels",
        lead: "Factor the left half first, then use it to update the right half. Factor the right half and combine both sets of reflections into one compact representation.",
        body: [
          "The right panel cannot be factored until the left transform has been applied, so recursion does not erase the mathematical dependency. It does package work into cache- and register-friendly subproblems and creates reusable matrix-multiply shapes at each merge.",
          "The off-diagonal block of T is forced by multiplying (I−V₀T₀V₀ᵀ)(I−V₁T₁V₁ᵀ) and matching the result to I−VTVᵀ. This is an exact composition, not a heuristic fusion.",
        ],
        specialDiagram: "qr-panel-strategies",
        derivationLabel: "Combining panels",
        derivation: [
          [
            "Q<sub>0</sub> = I − V<sub>0</sub>T<sub>0</sub>V<sub>0</sub><sup>T</sup>, &nbsp; Q<sub>1</sub> = I − V<sub>1</sub>T<sub>1</sub>V<sub>1</sub><sup>T</sup>",
            "Each half panel has its own compact-WY representation.",
          ],
          [
            "A<sub>right</sub> ← Q<sub>0</sub><sup>T</sup>A<sub>right</sub>",
            "The right half must see the matrix produced by the left-half reflectors.",
          ],
          [
            "V = [V<sub>0</sub>, V<sub>1</sub>]",
            "Concatenate reflector bases after both halves have been generated.",
          ],
          [
            "T = [ T<sub>0</sub> &nbsp; −T<sub>0</sub>(V<sub>0</sub><sup>T</sup>V<sub>1</sub>)T<sub>1</sub> ; 0 &nbsp; T<sub>1</sub> ]",
            "The cross term preserves the ordered product Q₀Q₁ in one upper-triangular factor.",
          ],
        ],
        resultTitle: "Implementation consequence",
        result:
          "Recursion changes synchronization and locality while preserving exactly the same reflector product. Leaf size becomes a hardware tuning parameter rather than a new numerical method.",
      },
      {
        short: "The 352 × 352 case",
        title: "Trace the panel through the GPU kernels",
        lead: "For n = 352, the GPU factors 128 columns first. The compact factors from that panel update the remaining 224 columns before the final kernel runs.",
        body: [
          "The first two-CTA cluster emits compact H and τ plus both FP32 and FP16 views of V. The Gram uses FP16 V operands with FP32 accumulation/output; a specialized kernel builds diagonal blocks of the apply-oriented T_apply, and bmm/baddbmm completes its cross block.",
          "The far apply is explicit: FP32 V forms VᵀC, T_apply couples that workspace, then FP16 V and a converted workspace feed the final baddbmm with FP32 output. The remaining 224×224 square is terminal, so its megakernel emits compact H and τ without another external far update. These are real source boundaries, not PLASMA task names.",
        ],
        derivationLabel: "Kernel sequence",
        derivation: [
          [
            "A<sub>:,0:128</sub> → (H<sub>0</sub>, τ<sub>0</sub>, V<sub>32</sub>, V<sub>16</sub>)",
            "qr2_mega_n352_p0 factors one 352×128 panel with a two-CTA cluster and emits two precision views for later library operations.",
          ],
          [
            "G = V<sub>16</sub><sup>T</sup>V<sub>16</sub> → T<sub>apply</sub>",
            "Gram accumulation/output is FP32. The specialized small-T kernel builds leaf blocks; library bmm/baddbmm completes cross coupling.",
          ],
          [
            "C ← C − V<sub>16</sub>[T<sub>apply</sub>(V<sub>32</sub><sup>T</sup>C)]",
            "The real route crosses three explicit library matmul boundaries; the final operation keeps FP32 output semantics.",
          ],
          [
            "C<sub>224×224</sub> → (H<sub>tail</sub>, τ<sub>tail</sub>)",
            "The terminal two-CTA megakernel finishes the square tail; it does not emit unused V or schedule another far update.",
          ],
        ],
        flow: [
          ["PANEL128", "2-CTA panel cluster", "compact H, τ, V32, V16"],
          ["GRAM + T", "library + small kernel", "FP16 operands · FP32 result"],
          ["FAR APPLY", "three library matmuls", "project · couple · lift"],
          ["TAIL224", "terminal 2-CTA cluster", "compact output only"],
        ],
        resultTitle: "Blocked QR in actual launch terms",
        result:
          "The algorithmic boundary from chapter 3 survives, but one box is not one kernel: panel work is fused, large products stay in library matmuls, and the terminal leaf compiles out data no later stage consumes.",
      },
      {
        short: "The fast path",
        title: "Check the input before taking a shortcut",
        lead: "For two 4096 × 4096 matrices, the implementation samples the input before choosing Cholesky QR. This quick check cannot guarantee that the matrices are well conditioned.",
        body: [
          "For a tall active panel X with full column rank, form G=XᵀX and factor G=RᵀR. Then Q=XR⁻¹ is orthonormal in exact arithmetic. This is attractive on a GPU because the expensive operations are Gram formation and matrix multiplication.",
          "Q is only an internal panel basis. The selected path applies a sign convention and reconstructs standard FP32 compact Householder H, τ, V, and T data, then composes 64-column children into 128- and 256-column blocks. CholeskyQR is not the returned representation.",
          "Finite precision changes the domain: κ(G)=κ(X)². The implementation therefore checks sampled column-scale ratios, trailing-column correlation, sampled row-scale ratios, and a far-entry signal before dispatch. If that pre-guard fails, Python calls torch.geqrf. The route itself does not add a post-solve residual gate; the external checker remains authoritative for the returned compact QR factors.",
        ],
        derivation: [
          [
            "route(A) = guarded Gram/CholeskyQR if g<sub>sample</sub>(A), otherwise torch.geqrf",
            "The sampled predicate runs before the specialized solve. A cached unchanged tensor may reuse its prior route decision.",
          ],
          [
            "G=X<sup>T</sup>X, &nbsp; κ<sub>2</sub>(G)=κ<sub>2</sub>(X)<sup>2</sup>",
            "Only the admitted path forms the Gram matrix. The squared-conditioning identity explains the risk; it is not what the gate computes.",
          ],
          [
            "G=R<sup>T</sup>R",
            "A 64-column Cholesky micro-panel produces the internal triangular factor.",
          ],
          [
            "Q<sub>p</sub>=XR<sup>−1</sup> &nbsp; ⇒ &nbsp; Q<sub>p</sub><sup>T</sup>Q<sub>p</sub>=I",
            "In exact arithmetic the internal panel basis is orthonormal, but it is not yet the public compact representation.",
          ],
          [
            "Q̃<sub>p</sub>=Q<sub>p</sub>D, &nbsp; R̃=DR &nbsp; ⇒ &nbsp; reconstruct(H,τ,V,T)",
            "Column-sign freedom restores the standard Householder convention. The signed reconstruction writes the public FP32 compact factors.",
          ],
        ],
        derivationLabel: "Input checks",
        resultTitle: "Production principle",
        result:
          "Use the algebraically cheaper route only inside its guarded input domain. Here the fallback happens before the specialized solve; output correctness is still judged independently against the public compact-QR contract.",
      },
    ],
  },
  eigh: {
    question: "How can we split a matrix and keep its eigenvalues?",
    framing: [
      {
        title: "Change coordinates",
        detail: "Applying an orthogonal change of basis preserves every eigenvalue.",
        math: "A'=H^{§mathsf T}AH,§qquad §lambda_i(A')=§lambda_i(A)",
      },
      {
        title: "Reduce to a chain",
        detail: "Householder reflections clear all but three diagonals. Each row now connects only to its immediate neighbors.",
        math: "T=Q_H^{§mathsf T}AQ_H",
      },
      {
        title: "Solve and merge",
        detail: "Split the chain, solve the two halves independently and restore their coupling with a rank-one update.",
        math: "T§to(T_1§oplus T_2)+§rho uu^{§mathsf T}§to D+§rho zz^{§mathsf T}",
      },
    ],
    invariants: [
      "Eigenvalues are returned in ascending order and Q has orthonormal columns.",
      "Eigenvector signs are arbitrary; bases inside repeated eigenspaces may rotate.",
      "Residual and orthogonality—not elementwise comparison—define correctness.",
    ],
    notation: [
      ["A", "real symmetric input"],
      ["T", "symmetric tridiagonal reduction"],
      ["D", "merged child eigenvalues"],
      ["ρzzᵀ", "rank-one coupling"],
      ["S", "eigenvectors of T"],
      ["Qₕ", "accumulated Householder basis"],
    ],
    chapters: [
      {
        short: "Eigenvectors",
        title: "What makes an eigenbasis valid?",
        lead: "For real symmetric A, the spectral theorem guarantees an orthonormal basis of eigenvectors. It also explains why a valid output can differ elementwise from a reference.",
        body: [
          "If q is an eigenvector, then −q is equally valid. If several eigenvalues are equal, any orthogonal rotation of their eigenvectors spans the same invariant subspace. Sorting eigenvalues removes permutation ambiguity but cannot remove sign or clustered-subspace ambiguity.",
          "Test the defining equations. A small spectral residual says each returned vector behaves like an eigenvector; a small orthogonality defect says those vectors form a stable basis.",
        ],
        derivation: [
          [
            "A = A<sup>T</sup> &nbsp; ⇒ &nbsp; A = QΛQ<sup>T</sup>",
            "The spectral theorem gives real Λ and an orthogonal Q.",
          ],
          [
            "AQ = QΛ",
            "Each column qᵢ satisfies Aqᵢ=λᵢqᵢ; this is the reconstruction invariant in factored form.",
          ],
          [
            "Q<sup>T</sup>Q = I",
            "Eigenvectors associated with distinct eigenvalues are orthogonal and can be normalized.",
          ],
          [
            "res = ‖AQ−QΛ‖ / (‖A‖·‖Q‖), &nbsp; orth = ‖Q<sup>T</sup>Q−I‖",
            "These metrics are invariant to sign flips and valid rotations inside repeated eigenspaces.",
          ],
        ],
        resultTitle: "Correct comparison",
        result:
          "Do not compare Q element by element. Check eigenvalue order, finite values, the normalized residual, and orthogonality—especially for clustered spectra.",
      },
      {
        short: "Tridiagonal form",
        title: "Reduce the matrix to three diagonals",
        lead: "A symmetric matrix can be simplified one column at a time using the same reflector geometry as QR, but the reflector must act from both sides to preserve symmetry.",
        body: [
          "Choose Hₖ to zero entries below the first subdiagonal in column k. Apply Hₖ from the left and Hₖᵀ from the right. Since Hₖ is orthogonal, this is a similarity transformation: the matrix representation changes while every eigenvalue remains unchanged.",
          "After n−2 steps, only the diagonal and first off-diagonals remain. Tridiagonal T stores O(n) numbers and admits specialized eigensolvers. Blocked compact-WY application moves much of the two-sided update toward matrix multiplication.",
        ],
        derivation: [
          [
            "H<sub>k</sub> = I − τ<sub>k</sub>v<sub>k</sub>v<sub>k</sub><sup>T</sup>, &nbsp; H<sub>k</sub><sup>T</sup>H<sub>k</sub>=I",
            "Build a reflector from the tail A[k+1:n,k].",
          ],
          [
            "A<sup>(k+1)</sup> = H<sub>k</sub>A<sup>(k)</sup>H<sub>k</sub><sup>T</sup>",
            "The two-sided update preserves symmetry and creates zeros in both column and row k.",
          ],
          [
            "A<sup>(k)</sup>x=λx &nbsp; ⇒ &nbsp; A<sup>(k+1)</sup>(H<sub>k</sub>x)=λ(H<sub>k</sub>x)",
            "Multiply the eigen-equation by Hₖ to prove that orthogonal similarity preserves eigenvalues.",
          ],
          [
            "T = Q<sub>H</sub><sup>T</sup>AQ<sub>H</sub>, &nbsp; Q<sub>H</sub>=H<sub>0</sub>H<sub>1</sub>⋯H<sub>n−3</sub>",
            "The accumulated reflectors connect the dense problem to its tridiagonal representation.",
          ],
        ],
        flow: [
          ["SELECT", "column tail", "construct vₖ and τₖ"],
          ["LEFT", "HₖA", "annihilate the column tail"],
          ["RIGHT", "(HₖA)Hₖᵀ", "restore symmetric similarity"],
          ["ACCUMULATE", "Qₕ", "needed for final eigenvectors"],
        ],
        resultTitle: "First transformation",
        result:
          "Dense A and tridiagonal T have the same eigenvalues. Their eigenvectors differ by Qₕ, which can be stored as compact reflectors and replayed later.",
      },
      {
        short: "Divide and conquer",
        title: "Separate two smaller eigenproblems",
        lead: "A tridiagonal matrix can be cut at one off-diagonal entry. The two halves become independent, and the removed coupling is represented exactly as a rank-one update.",
        body: [
          "Solve the two child eigensystems independently. Their block-diagonal eigenvector matrix transforms the children into a diagonal matrix D. In that basis, the entire merge problem is diagonal plus ρzzᵀ.",
          "This is why divide-and-conquer exposes parallelism: leaves and sibling subtrees are independent. Synchronization occurs only at merge levels, where the rank-one secular problem couples their spectra.",
        ],
        derivation: [
          [
            "T = [ T<sub>1</sub> &nbsp; 0 ; 0 &nbsp; T<sub>2</sub> ] + ρuu<sup>T</sup>",
            "Choose u with support on the two boundary coordinates so the rank-one term restores the cut coupling and diagonal correction.",
          ],
          [
            "T<sub>1</sub>=Q<sub>1</sub>D<sub>1</sub>Q<sub>1</sub><sup>T</sup>, &nbsp; T<sub>2</sub>=Q<sub>2</sub>D<sub>2</sub>Q<sub>2</sub><sup>T</sup>",
            "The child eigensolves are independent and can run concurrently.",
          ],
          [
            "Q<sub>c</sub>=diag(Q<sub>1</sub>,Q<sub>2</sub>), &nbsp; D=diag(D<sub>1</sub>,D<sub>2</sub>)",
            "Assemble the children into a block-diagonal basis.",
          ],
          [
            "Q<sub>c</sub><sup>T</sup>TQ<sub>c</sub> = D + ρzz<sup>T</sup>, &nbsp; z=Q<sub>c</sub><sup>T</sup>u",
            "The dense merge has been reduced to a diagonal matrix plus one rank-one perturbation.",
          ],
        ],
        resultTitle: "Parallel structure",
        result:
          "The computation forms a tree: independent tridiagonal leaves at the bottom, rank-one secular merges above them, and a final eigenvector composition at the root.",
      },
      {
        short: "The secular equation",
        title: "Locate the eigenvalues after a merge",
        lead: "The rank-one correction reduces the merge to a scalar equation. Its poles tell us where to search for each eigenvalue.",
        body: [
          "Start from the eigen-equation and isolate (D−λI)q. Away from a diagonal pole dᵢ, the inverse is trivial because D is diagonal. The remaining unknown scale zᵀq cancels, leaving one scalar condition for λ.",
          "For ρ>0 and sorted, non-deflated dᵢ, the secular function is monotone between adjacent poles and its roots interlace them. Deflation handles repeated poles or negligible zᵢ before root finding. Once λ is known, q has Cauchy form and is normalized.",
        ],
        derivation: [
          [
            "(D + ρzz<sup>T</sup>)q = λq",
            "This is the rank-one merge eigenproblem produced by the previous chapter.",
          ],
          [
            "(D−λI)q = −ρz(z<sup>T</sup>q)",
            "Move the diagonal eigenvalue term to the left and factor the rank-one scalar zᵀq.",
          ],
          [
            "q = −ρ(z<sup>T</sup>q)(D−λI)<sup>−1</sup>z",
            "Because D is diagonal, component i is proportional to zᵢ/(dᵢ−λ).",
          ],
          [
            "1 + ρz<sup>T</sup>(D−λI)<sup>−1</sup>z = 1 + ρ∑<sub>i</sub> z<sub>i</sub><sup>2</sup>/(d<sub>i</sub>−λ) = 0",
            "Left-multiply by zᵀ and cancel the nonzero scale to obtain the secular equation.",
          ],
          [
            "q<sub>i</sub> ∝ z<sub>i</sub>/(d<sub>i</sub>−λ), &nbsp; then q ← q/‖q‖<sub>2</sub>",
            "The eigenvector is recovered from the same denominators used during root solving.",
          ],
        ],
        resultTitle: "Numerical responsibility",
        result:
          "Pole-aware brackets, deflation, stable evaluation near dᵢ, and reorthogonalization for clustered roots are part of a correct secular solver—not optional refinements.",
      },
      {
        short: "Back-transform",
        title: "Recover the original eigenvectors",
        lead: "Each merge returns vectors in the basis of its two subproblems. Combine those bases up the tree, then undo the reduction to recover the eigenvectors of A.",
        body: [
          "Let S contain eigenvectors of T after all merge-level compositions. Since T=QₕᵀAQₕ, multiplying by Qₕ converts each eigenvector of T into an eigenvector of A. Reflectors can be replayed in blocks using compact WY, so dense Qₕ never has to exist independently.",
          "A polar Newton–Schulz correction can reduce a small orthogonality defect, but it does not replace validation. Any repair changes the basis and must be followed by residual, orthogonality, ordering, and finiteness checks.",
        ],
        derivation: [
          [
            "TS = SΛ, &nbsp; S<sup>T</sup>S=I",
            "S is the eigenbasis of the tridiagonal problem after all rank-one merges.",
          ],
          [
            "T = Q<sub>H</sub><sup>T</sup>AQ<sub>H</sub> &nbsp; ⇒ &nbsp; A(Q<sub>H</sub>S) = (Q<sub>H</sub>S)Λ",
            "Substitute TS=SΛ and multiply by Qₕ to recover eigenvectors of A.",
          ],
          [
            "Q = Q<sub>H</sub>S",
            "This is the back-transform; compact-WY replay makes its dominant work GEMM-shaped.",
          ],
          [
            "Q<sub>new</sub> = ½Q(3I−Q<sup>T</sup>Q)",
            "One Newton–Schulz polar step contracts a sufficiently small orthogonality error.",
          ],
          [
            "accept ⇔ sorted(λ) ∧ finite(Q,λ) ∧ res≤ε<sub>r</sub> ∧ orth≤ε<sub>q</sub>",
            "The certificate, not the repair formula, is authoritative.",
          ],
        ],
        resultTitle: "Third transformation",
        result:
          "The conceptual path is A → T → secular merges → S → Q. Each arrow preserves a stated invariant and creates a different GPU workload.",
      },
      {
        short: "GPU dispatch",
        title: "Choose a solver for the batch",
        lead: "For n = 512, the GPU summarizes the whole batch in a single bitmask. Python reads those flags to select a specialized path or the general solver.",
        body: [
          "Three Triton launches compute row summaries, reduce them to five scalars per matrix, and then reduce the batch to one heuristic route bitmask. The bitmask consumes trace, Frobenius energy, the min/max row energy, and four sampled off-diagonal entries; max row L1 is retained as scale metadata for later paths. flags.item() makes the bitmask host-visible.",
          "Python evaluates the resulting bit tests in source order. A shortcut may return directly; the clustered candidate can decline and fall through to the general solver. These are source-specific admissions, not proofs of matrix structure. Some specialist paths apply route-specific checks or repairs; the four-probe shortcut has no shared internal certificate. The public contract remains authoritative.",
        ],
        specialDiagram: "eigh-certified-portfolio",
        derivationLabel: "Dispatch logic",
        derivation: [
          [
            "e<sub>i</sub>=∑<sub>j</sub>a<sub>ij</sub><sup>2</sup>, &nbsp; d<sub>i</sub>=a<sub>ii</sub>, &nbsp; s<sub>i</sub>=∑<sub>j</sub>|a<sub>ij</sub>|",
            "Row energy, diagonal, and row L1 summaries are the raw inputs to the n=512 route probe.",
          ],
          [
            "φ = bitmask(trace,‖A‖<sub>F</sub><sup>2</sup>, min e<sub>i</sub>, max e<sub>i</sub>, four sampled off-diagonals)",
            "One Triton program reduces the per-matrix summaries into a batch-wide heuristic bitmask.",
          ],
          [
            "route = dispatch(n, batch, flags.item())",
            "The scalar read synchronizes the decision point. Python evaluates an ordered dispatch; a guarded attempt may decline and continue to the general path.",
          ],
          [
            "AQ=QΛ, &nbsp; QᵀQ=I, &nbsp; sorted(Λ), &nbsp; finite(Q,Λ)",
            "This public contract is universal. Internal repair and fallback are route-specific rather than one fabricated common launch sequence.",
          ],
        ],
        resultTitle: "Production principle",
        result:
          "The internal artifact name is provenance, not mathematics. What matters pedagogically is the observable route semantics: batch summary → host-visible branch → route-specific safety → one public contract.",
      },
    ],
  },
};

function decodeTex(value) {
  return value.replaceAll("§", "\\");
}

// Prose is allowed to explain mathematics, but it must not impersonate typeset
// mathematics with Unicode subscripts such as lⱼⱼ.  These tokens are replaced
// once, from longest to shortest, by real inline TeX.  The original token stays
// as the no-CDN fallback.
const PROSE_MATH_TOKENS = [
  ["(ℓ₃₂,ℓ₄₂,ℓ₅₂)", "(§ell_{32},§ell_{42},§ell_{52})"],
  ["a₄₂", "a_{42}"],
  ["ℓ₂₂", "§ell_{22}"],
  ["k ≤ min(i,j)", "k§le§min(i,j)"],
  ["(D,z,ρ)", "(D,z,§rho)"],
  ["D and z", "D§;§text{and}§;z"],
  ["v and τ", "v§;§text{and}§;§tau"],
  ["v, τ", "v,§tau"],
  ["b × b", "b§times b"],
  ["0,…,j−1", "0,§ldots,j-1"],
  ["k&lt;j", "k<j"],
  ["i&gt;j", "i>j"],
  ["(i,j)", "(i,j)"],
  ["(j,j)", "(j,j)"],
  ["j:n", "j:n"],
  ["(I−V₀T₀V₀ᵀ)(I−V₁T₁V₁ᵀ)", "(I-V_0T_0V_0^{§mathsf T})(I-V_1T_1V_1^{§mathsf T})"],
  ["Aqᵢ=λᵢqᵢ", "Aq_i=§lambda_iq_i"],
  ["zᵢ/(dᵢ−λ)", "z_i/(d_i-§lambda)"],
  ["±‖x‖e₁", "§pm§lVert x§rVert_2e_1"],
  ["+‖x‖e₁", "+§lVert x§rVert_2e_1"],
  ["I−VTVᵀ", "I-VTV^{§mathsf T}"],
  ["VTVᵀ", "VTV^{§mathsf T}"],
  ["Hₙ₋₁⋯H₁H₀A", "H_{n-1}§cdots H_1H_0A"],
  ["H₀H₁⋯Hₙ₋₁", "H_0H_1§cdots H_{n-1}"],
  ["g₀,…,gₙ₋₁", "g_0,§ldots,g_{n-1}"],
  ["QₕᵀAQₕ", "Q_H^{§mathsf T}AQ_H"],
  ["QₕS", "Q_HS"],
  ["Hₖᵀ", "H_k^{§mathsf T}"],
  ["A→T→S→Q", "A§to T§to S§to Q"],
  ["κ(G)=κ(X)²", "§kappa_2(G)=§kappa_2(X)^2"],
  ["Q=XR⁻¹", "Q=XR^{-1}"],
  ["A≈LLᵀ", "A§approx LL^{§mathsf T}"],
  ["LLᵀ−A", "LL^{§mathsf T}-A"],
  ["A = LLᵀ", "A=LL^{§mathsf T}"],
  ["A=LLᵀ", "A=LL^{§mathsf T}"],
  ["Hⱼᵀ=Hⱼ", "H_j^{§mathsf T}=H_j"],
  ["Hⱼ⁻¹=Hⱼ", "H_j^{-1}=H_j"],
  ["QᵀQ ≈ I", "Q^{§mathsf T}Q§approx I"],
  ["QR ≈ A", "QR§approx A"],
  ["x−αe₁", "x-§alpha e_1"],
  ["τvᵀv", "§tau v^{§mathsf T}v"],
  ["dL·dLᵀ", "§mathrm dL(§mathrm dL)^{§mathsf T}"],
  ["D−λI", "D-§lambda I"],
  ["D+ρzzᵀ", "D+§rho zz^{§mathsf T}"],
  ["ρzzᵀ", "§rho zz^{§mathsf T}"],
  ["xᵀAx", "x^{§mathsf T}Ax"],
  ["XᵀX", "X^{§mathsf T}X"],
  ["RᵀR", "R^{§mathsf T}R"],
  ["VᵀC", "V^{§mathsf T}C"],
  ["QᵀQ", "Q^{§mathsf T}Q"],
  ["Q⁻¹", "Q^{-1}"],
  ["Qᵀ", "Q^{§mathsf T}"],
  ["Aᵀ", "A^{§mathsf T}"],
  ["LLᵀ", "LL^{§mathsf T}"],
  ["‖x‖₂", "§lVert x§rVert_2"],
  ["αe₁", "§alpha e_1"],
  ["zᵀq", "z^{§mathsf T}q"],
  ["vᵀv", "v^{§mathsf T}v"],
  ["S⁽ᵖ⁾", "S^{(p)}"],
  ["H⁽ᵖ⁾", "H^{(p)}"],
  ["A₀₀", "A_{00}"],
  ["A₁₀", "A_{10}"],
  ["A₁₁", "A_{11}"],
  ["L₀₀", "L_{00}"],
  ["L₁₀", "L_{10}"],
  ["L₁₁", "L_{11}"],
  ["V₀", "V_0"],
  ["V₁", "V_1"],
  ["T₀", "T_0"],
  ["T₁", "T_1"],
  ["Q₀", "Q_0"],
  ["Q₁", "Q_1"],
  ["Qₚ", "Q_p"],
  ["Qₕ", "Q_H"],
  ["Hⱼ", "H_j"],
  ["Hₖ", "H_k"],
  ["vⱼ", "v_j"],
  ["vₖ", "v_k"],
  ["τₖ", "§tau_k"],
  ["lⱼⱼ", "§ell_{jj}"],
  ["ℓⱼⱼ", "§ell_{jj}"],
  ["ℓᵢⱼ", "§ell_{ij}"],
  ["qᵢ", "q_i"],
  ["λᵢ", "§lambda_i"],
  ["dᵢ", "d_i"],
  ["zᵢ", "z_i"],
  ["x₁", "x_1"],
  ["e₁", "e_1"],
  ["Λ", "§Lambda"],
  ["λ", "§lambda"],
  ["ρ", "§rho"],
  ["τ", "§tau"],
  ["α", "§alpha"],
  ["β", "§beta"],
];

const PROSE_MATH_BY_TOKEN = new Map(PROSE_MATH_TOKENS);
const PROSE_MATH_PATTERN = new RegExp(
  [...PROSE_MATH_BY_TOKEN.keys()]
    .sort((left, right) => right.length - left.length)
    .map((token) => token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .join("|"),
  "g",
);

function richMath(value) {
  return value.replace(PROSE_MATH_PATTERN, (token) =>
    mathMarkup(PROSE_MATH_BY_TOKEN.get(token), token, true));
}

function sourceIdentifierMarkup(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll("_", "_<wbr>");
}

const NOTATION_MATH = {
  cholesky: [
    ["§source{A}", "source"],
    ["§solve{L}", "solve"],
    ["j", "neutral"],
    ["§error{S}", "error"],
    ["b", "neutral"],
    ["§error{R}", "error"],
    ["§known{§mathcal Q(§cdot)}", "known"],
  ],
  qr: [
    ["§source{x}", "source"],
    ["§solve{v},§,§solve{§tau}", "solve"],
    ["§solve{V},§,§solve{T}", "solve"],
    ["§source{C}", "source"],
    ["b", "neutral"],
    ["§solve{R}", "solve"],
  ],
  eigh: [
    ["§source{A}", "source"],
    ["§error{T}", "error"],
    ["§known{D}", "known"],
    ["§known{§rho zz^{§mathsf T}}", "known"],
    ["§solve{S}", "solve"],
    ["§known{Q_H}", "known"],
  ],
};

const TUTORIAL_MATH = {
  cholesky: [
    [
      "§source{a_{ij}}=(§solve{L}§solve{L}^{§mathsf T})_{ij}=§sum_{k=0}^{§min(i,j)}§solve{§ell_{ik}§ell_{jk}}",
      "§source{a_{jj}}=§known{§sum_{k§lt j}§ell_{jk}^{2}}+§solve{§ell_{jj}^{2}}",
      "§solve{§ell_{jj}}=§sqrt{§error{§source{a_{jj}}-§known{§sum_{k§lt j}§ell_{jk}^{2}}}}",
      "§solve{§ell_{ij}}=§frac{§error{§source{a_{ij}}-§known{§sum_{k§lt j}§ell_{ik}§ell_{jk}}}}{§solve{§ell_{jj}}}",
    ],
    [
      "§begin{aligned}§source{A}&=§begin{bmatrix}A_{00}&A_{10}^{§mathsf T}§§A_{10}&A_{11}§end{bmatrix},§§§solve{L}&=§begin{bmatrix}L_{00}&0§§L_{10}&L_{11}§end{bmatrix}§end{aligned}",
      "§source{A_{00}}=§solve{L_{00}}§solve{L_{00}}^{§mathsf T}",
      "§begin{aligned}§source{A_{10}}&=§solve{L_{10}}§known{L_{00}^{§mathsf T}}§§§Longrightarrow§quad §solve{L_{10}}&=§source{A_{10}}§known{L_{00}^{-§mathsf T}}§end{aligned}",
      "§error{S}=§source{A_{11}}-§known{L_{10}L_{10}^{§mathsf T}}=§solve{L_{11}L_{11}^{§mathsf T}}",
    ],
    [
      "§solve{L_{kk}}§leftarrow §operatorname{chol}§!§left(§source{A_{kk}}§right)",
      "§solve{L_{ik}}§leftarrow §source{A_{ik}}§known{L_{kk}^{-§mathsf T}}",
      "§source{A_{ii}}§leftarrow §source{A_{ii}}-§known{L_{ik}L_{ik}^{§mathsf T}}",
      "§source{A_{ij}}§leftarrow §source{A_{ij}}-§known{L_{ik}L_{jk}^{§mathsf T}}",
    ],
    [
      "§solve{L_{10}}§known{L_{00}^{§mathsf T}}=§source{A_{10}}",
      "§begin{aligned}§known{U}&=§known{L_{00}^{-1}}§§§known{L_{00}^{-§mathsf T}}&=§known{U^{§mathsf T}}§end{aligned}",
      "§solve{L_{10}}=§source{A_{10}}§known{U^{§mathsf T}}",
      "§error{S}=§source{A_{11}}-(§source{A_{10}}§known{U^{§mathsf T}})(§source{A_{10}}§known{U^{§mathsf T}})^{§mathsf T}",
    ],
    [
      "§begin{aligned}F(§solve{L})&=§solve{L}§solve{L}^{§mathsf T}-§source{A},§§§error{R^{(t)}}&=§source{A}-L^{(t)}L^{(t)§mathsf T}§end{aligned}",
      "§mathrm d(LL^{§mathsf T})=(§mathrm dL)L^{§mathsf T}+L(§mathrm dL)^{§mathsf T}",
      "§solve{§Delta §ell_{ij}}§approx §frac{§error{R_{ij}}}{§known{§ell_{jj}}}",
      "§solve{§ell_{ij}^{(t+1)}}=§ell_{ij}^{(t)}+§alpha_t(j/n)§frac{§error{R_{ij}^{(t)}}}{§known{§ell_{jj}^{(t)}}}",
    ],
    [
      "§known{H^{(p)}}=§sum_{k§lt p}§mathcal Q(L_k)§mathcal Q(L_k)^{§mathsf T}",
      "§error{S^{(p)}}=§source{A^{(p)}}-§known{H^{(p)}}",
      "§error{E^{(p)}}=§source{A}-L^{(p)}L^{(p)§mathsf T}",
      "§law{§operatorname{accept}}§iff §left§{§begin{aligned}§operatorname{finite}(L)&§§§operatorname{diag}(L)&>0§§§operatorname{triu}(L,1)&=0§§§frac{§lVert A-LL^{§mathsf T}§rVert}{§lVert A§rVert}&§le §varepsilon§end{aligned}§right.",
    ],
  ],
  qr: [
    [
      "§begin{aligned}§solve §beta&=-§operatorname{copysign}(§lVert §source x§rVert_2,x_1)§§§solve u&=§source x-§solve §beta e_1§end{aligned}",
      "§solve v=§frac{§solve u}{u_1},§qquad §solve{v_1}=1",
      "§begin{aligned}§solve §tau&=§frac{2}{v^{§mathsf T}v}=§frac{§beta-x_1}{§beta}§§§solve H&=I-§solve{§tau vv^{§mathsf T}}§end{aligned}",
      "§law{H^{§mathsf T}H}=I,§qquad §solve H§source x=§solve §beta e_1",
    ],
    [
      "§solve{R}=H_{n-1}§cdots H_1H_0§source{A}",
      "§law{Q}=H_0H_1§cdots H_{n-1}",
      "§begin{aligned}§law{Q^{§mathsf T}Q}&=H_{n-1}§cdots H_0§§&§quad H_0§cdots H_{n-1}§§&=I§end{aligned}",
      "§begin{aligned}§operatorname{storage}(§widehat A)&=§operatorname{upper}(§solve R)§§&§quad+§operatorname{strictlower}§{v_j§}§end{aligned}",
    ],
    [
      "§begin{aligned}§law{Q_p}&=H_0H_1§cdots H_{b-1}§§&=I-§solve{VTV^{§mathsf T}}§end{aligned}",
      "§begin{aligned}§solve{T_{jj}}&=§solve{§tau_j}§§§solve{T_{0:j,j}}&=-§tau_j§solve{T_{0:j,0:j}}(§solve{V_{:,0:j}^{§mathsf T}v_j})§end{aligned}",
      "§known{W}=§solve{T}^{§mathsf T}(§solve{V}^{§mathsf T}§source{C})",
      "§source{C}§leftarrow §source{C}-§solve{V}§known{W}",
    ],
    [
      "§begin{aligned}§law{Q_0}&=I-V_0T_0V_0^{§mathsf T},§§§law{Q_1}&=I-V_1T_1V_1^{§mathsf T}§end{aligned}",
      "§source{A_{§mathrm{right}}}§leftarrow §law{Q_0^{§mathsf T}}§source{A_{§mathrm{right}}}",
      "§solve{V}=§begin{bmatrix}V_0&V_1§end{bmatrix}",
      "§solve{T}=§begin{bmatrix}T_0&-T_0(V_0^{§mathsf T}V_1)T_1§§0&T_1§end{bmatrix}",
    ],
    [
      "§source{A_{:,0:128}}§longrightarrow(§solve H_0,§solve §tau_0,§solve{V_{32}},§solve{V_{16}})",
      "§known G=§solve{V_{16}^{§mathsf T}V_{16}}§longrightarrow §solve{T_{§mathrm{apply}}}",
      "§source C§leftarrow §source C-§solve{V_{16}}§bigl[§solve{T_{§mathrm{apply}}}(§solve{V_{32}^{§mathsf T}}§source C)§bigr]",
      "§source{C_{224§times224}}§longrightarrow(§solve{H_{§mathrm{tail}}},§solve{§tau_{§mathrm{tail}}})",
    ],
    [
      "§begin{aligned}g_{§mathrm{sample}}(§source A)&§Rightarrow §operatorname{CholeskyQR}§§§neg g_{§mathrm{sample}}(§source A)&§Rightarrow §operatorname{torch.geqrf}§end{aligned}",
      "§begin{aligned}§known G&=§source X^{§mathsf T}§source X§§§error{§kappa_2(G)}&=§error{§kappa_2(X)^2}§end{aligned}",
      "§known G=§solve R^{§mathsf T}§solve R",
      "§begin{aligned}§solve{Q_p}&=§source X§solve R^{-1}§§§law{Q_p^{§mathsf T}Q_p}&=I§end{aligned}",
      "§begin{aligned}§solve{§widetilde Q_p}&=§solve{Q_p}§known D,§quad §solve{§widetilde R}=§known D§solve R§§§source X&=§solve{§widetilde Q_p§widetilde R}§longrightarrow(§solve H,§solve §tau,§solve V,§solve T)§end{aligned}",
    ],
  ],
  eigh: [
    [
      "§source{A}=§source{A}^{§mathsf T}§quad§Longrightarrow§quad §source{A}=§solve{Q}§law{§Lambda}§solve{Q}^{§mathsf T}",
      "§source{A}§solve{Q}=§solve{Q}§law{§Lambda}",
      "§law{Q^{§mathsf T}Q}=I",
      "§begin{aligned}§error{r}&=§frac{§lVert AQ-Q§Lambda§rVert}{§lVert A§rVert§,§lVert Q§rVert}§§§error{o}&=§lVert Q^{§mathsf T}Q-I§rVert§end{aligned}",
    ],
    [
      "§begin{aligned}§solve{H_k}&=I-§tau_kv_kv_k^{§mathsf T}§§§law{H_k^{§mathsf T}H_k}&=I§end{aligned}",
      "§error{A^{(k+1)}}=§solve{H_k}§source{A^{(k)}}§solve{H_k}^{§mathsf T}",
      "§begin{aligned}A^{(k)}x&=§lambda x,§§A^{(k+1)}(H_kx)&=§lambda(H_kx)§end{aligned}",
      "§begin{aligned}§error{T}&=§known{Q_H}^{§mathsf T}§source{A}§known{Q_H},§§§known{Q_H}&=H_0H_1§cdots H_{n-3}§end{aligned}",
    ],
    [
      "§error{T}=§begin{bmatrix}T_1&0§§0&T_2§end{bmatrix}+§known{§rho uu^{§mathsf T}}",
      "§begin{aligned}T_1&=Q_1D_1Q_1^{§mathsf T}§§T_2&=Q_2D_2Q_2^{§mathsf T}§end{aligned}",
      "§begin{aligned}§known{Q_c}&=§operatorname{diag}(Q_1,Q_2),§§§known{D}&=§operatorname{diag}(D_1,D_2)§end{aligned}",
      "§begin{aligned}§known{Q_c}^{§mathsf T}§error{T}§known{Q_c}&=§known{D+§rho zz^{§mathsf T}}§§z&=Q_c^{§mathsf T}u§end{aligned}",
    ],
    [
      "(§known D+§known{§rho zz^{§mathsf T}})§solve q=§law §lambda§solve q",
      "(§known D-§law §lambda I)§solve q=-§rho z(z^{§mathsf T}q)",
      "§solve q=-§rho(z^{§mathsf T}q)(§known D-§law §lambda I)^{-1}z",
      "§begin{aligned}§law{f(§lambda)}&=1+§rho z^{§mathsf T}(D-§lambda I)^{-1}z§§&=1+§rho§sum_i§frac{z_i^2}{d_i-§lambda}=0§end{aligned}",
      "§begin{aligned}§solve{q_i}&§propto §frac{z_i}{d_i-§law §lambda}§§§solve q&§leftarrow §frac{q}{§lVert q§rVert_2}§end{aligned}",
    ],
    [
      "§error{T}§solve{S}=§solve{S}§law{§Lambda},§qquad §law{S^{§mathsf T}S}=I",
      "§begin{aligned}T&=§known{Q_H}^{§mathsf T}§source A§known{Q_H},§§§source A(§known{Q_H}§solve S)&=(§known{Q_H}§solve S)§law §Lambda§end{aligned}",
      "§solve Q=§known{Q_H}§solve S",
      "§solve{Q_{§mathrm{new}}}=§frac12§solve Q(3I-§solve Q^{§mathsf T}§solve Q)",
      "§law{§operatorname{accept}}§iff §left§{§begin{aligned}§mathrm{sorted}(§Lambda)&§§§mathrm{finite}(Q,§Lambda)&§§§error r&§le§varepsilon_r§§§error o&§le§varepsilon_q§end{aligned}§right.",
    ],
    [
      "§begin{aligned}§known{e_i}&=§sum_j §source{a_{ij}^2},§quad §known{d_i}=§source{a_{ii}}§§§known{s_i}&=§sum_j|§source{a_{ij}}|§end{aligned}",
      "§begin{aligned}p&=(§operatorname{tr}A,§lVert A§rVert_F^2,§min_i e_i,§max_i e_i)§§§known §phi&=§operatorname{bitmask}(p,§operatorname{samples}_4(A))§end{aligned}",
      "§begin{aligned}f&=§known{§phi.§operatorname{item}()}§§§operatorname{route}&=§operatorname{dispatch}(n,§operatorname{batch},f)§end{aligned}",
      "§begin{aligned}§source A§solve Q&=§solve Q§law §Lambda,§qquad §law{Q^{§mathsf T}Q}=I§§§operatorname{sorted}(§Lambda)&,§qquad §operatorname{finite}(Q,§Lambda)§end{aligned}",
    ],
  ],
};

function matrixStep(region, object, label, gpu, load, tone = "solve", view = "region") {
  return { region, object, label, gpu, load, tone, view };
}

// Every displayed algebraic step gets a concrete matrix region and a hardware
// consequence.  This is intentionally local: the label beside the matrix says
// exactly what the color means in that step.
const MATRIX_STEP_MAPS = {
  cholesky: [
    [
      matrixStep("entry", "a_{ij}", "one entry of the product", "one dot-product reduction · vector lanes", 2, "source", "chol-a"),
      matrixStep("row-history", "§{§ell_{jk}:k§lt j§}", "known part of row j", "warp reduction in registers / shared memory", 3, "known", "chol-history"),
      matrixStep("pivot", "§ell_{jj}", "current diagonal pivot", "one causal lane · sqrt and scalar checks", 1, "solve", "chol-pivot"),
      matrixStep("column", "§{§ell_{ij}:i>j§}", "new column below the pivot", "rows fan out across a panel CTA", 7, "solve", "chol-column"),
    ],
    [
      matrixStep("partition", "A_{00},A_{10},A_{11}", "the block boundary", "metadata only · no kernel yet", 1, "source"),
      matrixStep("block00", "A_{00}", "diagonal block", "POTRF panel CTA · latency-sensitive", 2, "solve"),
      matrixStep("block10", "A_{10}", "block column below the pivot", "TRSM / inverse-GEMM tiles", 7, "solve"),
      matrixStep("trailing", "S=A_{11}-L_{10}L_{10}^{§mathsf T}", "trailing Schur complement", "many independent SYRK/GEMM tiles · Tensor Cores", 12, "error"),
    ],
    [
      matrixStep("pivot", "A_{kk}", "one diagonal tile", "POTRF(k,k) · one critical CTA", 1, "solve"),
      matrixStep("column", "A_{ik},§ i>k", "tiles below the pivot", "TRSM fan-out · independent CTAs", 6, "solve"),
      matrixStep("diag", "A_{ii}", "diagonal trailing tiles", "SYRK tiles · Tensor Cores", 8, "known"),
      matrixStep("trailing", "A_{ij},§ i>j>k", "off-diagonal trailing tiles", "GEMM frontier · enough CTAs to fill the GPU", 12, "source"),
    ],
    [
      matrixStep("block10", "L_{10}L_{00}^{§mathsf T}=A_{10}", "the panel solve", "skinny triangular solve", 3, "source"),
      matrixStep("block00", "U=L_{00}^{-1}", "small inverse formed once", "one on-chip CTA · registers / shared memory", 2, "known"),
      matrixStep("block10", "L_{10}=A_{10}U^{§mathsf T}", "reuse U across the panel", "regular GEMM tiles · Tensor Cores", 9, "solve"),
      matrixStep("trailing", "S", "same exact Schur update", "wide SYRK/GEMM frontier", 12, "error"),
    ],
    [
      matrixStep("full", "R^{(t)}=A-L^{(t)}L^{(t)§mathsf T}", "remeasured residual matrix", "one tiled matmul plus subtraction", 12, "error"),
      matrixStep("lower", "§mathrm dL", "lower-triangular correction domain", "coupled triangular dependency", 4, "known"),
      matrixStep("entry", "§Delta §ell_{ij}", "one approximate correction", "elementwise wave in vector lanes", 7, "solve"),
      matrixStep("lower", "L^{(t+1)}", "all accepted corrections", "parallel lower-triangle wave, then residual GEMM", 11, "solve"),
    ],
    [
      matrixStep("history", "§mathcal Q(L_{§lt p})", "old quantized panel history", "packed history read from HBM", 8, "known"),
      matrixStep("trailing", "S^{(p)}", "current unexplained trailing matrix", "high-precision panel / residual tiles", 10, "error"),
      matrixStep("full", "E^{(p)}", "global reconstruction error", "certificate reduction over all tiles", 12, "error"),
      matrixStep("lower", "L", "candidate factor under the contract", "finite / structure / norm reductions", 5, "law"),
    ],
  ],
  qr: [
    [
      matrixStep("tail", "u=x-§beta e_1", "stable raw chord", "warp norm + copysign + vector subtraction", 2, "known", "qr-v"),
      matrixStep("tail", "v=u/u_1", "packed normal with v₁=1", "scale the tail; leading one stays implicit", 2, "solve", "qr-v"),
      matrixStep("tail", "§tau=(§beta-x_1)/§beta", "normalized reflector scale", "one warp scalar · tail-zero path writes τ=0", 1, "solve", "qr-v"),
      matrixStep("zero-column", "Hx=§beta e_1", "column tail becomes zero", "apply one reflector across trailing columns", 7, "law", "qr-hx"),
    ],
    [
      matrixStep("full", "A", "initial working matrix", "read matrix tiles from HBM", 5, "source"),
      matrixStep("upper-progress", "H_jA", "finished rows and current column", "one reflector chain inside a panel CTA", 3, "solve"),
      matrixStep("upper", "R", "upper-triangular result", "finished cells are never touched again", 4, "law"),
      matrixStep("packed", "§widehat A=(R,§{v_j§})", "R above the diagonal, reflector tails below", "one packed H buffer plus τ vector in HBM", 4, "known"),
    ],
    [
      matrixStep("wy-panel", "V,T", "completed reflector panel", "serial panel work kept on-chip", 3, "law"),
      matrixStep("small-block", "T_j", "one new coupling column", "specialized small-T recurrence / block builder", 2, "solve"),
      matrixStep("trailing", "W=T^{§mathsf T}(V^{§mathsf T}C)", "projection plus ordered coupling", "library bmm path · wide then small", 12, "known"),
      matrixStep("trailing", "C§leftarrow C-VW", "update every trailing column", "library matmul · Tensor-Core-eligible", 12, "source"),
    ],
    [
      matrixStep("left-panel", "Q_0", "completed left reflector group", "left 96-column leaf · two-CTA cluster", 2, "law"),
      matrixStep("right-panel", "Q_1", "right group after Q₀ᵀ near update", "three matmuls, then right 96-column two-CTA leaf", 2, "source"),
      matrixStep("wy-panel", "V=[V_0§;V_1]", "normals packed side by side", "V192 FP32 / FP16 views packed across both leaves", 4, "solve"),
      matrixStep("small-block", "T", "upper-triangular mathematical parent", "cross Gram + two bmm, then four-quadrant parent assembly", 2, "solve"),
    ],
    [
      matrixStep("wy-panel", "[V§mid T_{§mathrm{math}}]", "worked WY factors; production buffers are named below", "qr2_mega_n352_p0 emits H, τ, V32, and V16 separately", 4, "source"),
      matrixStep("gram", "G=V^{§mathsf T}V", "worked Gram only", "production continues into a specialized T builder + cross completion", 5, "known"),
      matrixStep("trailing", "C§leftarrow C-V_{16}W", "far trailing update", "three library matmul boundaries · FP32 output", 12, "solve"),
      matrixStep("packed", "§widehat A=(R,§{v_j§})", "worked packed H; τ is separate", "production tail kernel emits packed H and a separate τ vector", 4, "law"),
    ],
    [
      matrixStep("route", "g_{§mathrm{sample}}(A)", "pre-dispatch route flag", "cache miss: sampled CUDA kernel + one host-visible Boolean", 2, "law"),
      matrixStep("gram", "G=X^{§mathsf T}X", "Gram and squared-conditioning risk", "library matrix multiply · no condition-number kernel", 12, "error"),
      matrixStep("small-block", "G=R^{§mathsf T}R", "Cholesky factor of G", "64×64 Cholesky CTA · no inverse here", 2, "solve"),
      matrixStep("full", "Q_p=XR^{-1}", "internal orthonormal panel basis", "256-thread CTA · 16 rows/CTA · row-wise triangular solves", 12, "solve"),
      matrixStep("packed", "§widehat A=(R,§{v_j§})", "signed packed H; τ is separate", "write the public compact Householder representation", 5, "known"),
    ],
  ],
  eigh: [
    [
      matrixStep("symmetric", "A=A^{§mathsf T}", "paired symmetric entries", "read one triangle, mirror logically", 5, "source", "eigh-a"),
      matrixStep("eigenvectors", "AQ=Q§Lambda", "DCT columns; Λ = diag(1,2,4,7,11,16)", "batched matrix multiply for residual", 12, "solve", "eigh-q"),
      matrixStep("gram", "Q^{§mathsf T}Q", "eigenvector Gram matrix", "orthogonality GEMM", 12, "law", "eigh-gram"),
      matrixStep("full", "AQ-Q§Lambda", "spectral residual", "tile reduction into one certificate", 9, "error", "eigh-residual"),
    ],
    [
      matrixStep("tail", "v_k", "Householder vector from one column tail", "dependent vector reduction", 2, "solve"),
      matrixStep("dense", "H_kA^{(k)}H_k^{§mathsf T}", "two-sided similarity update", "left and right matrix-shaped updates", 10, "error"),
      matrixStep("symmetric", "§lambda_i", "spectrum stays unchanged", "no data movement: mathematical invariant", 1, "law"),
      matrixStep("band", "T", "tridiagonal matrix", "tridiagonal storage · write only 3n−2 entries", 4, "error"),
    ],
    [
      matrixStep("split", "T_1§oplus T_2+§rho uu^{§mathsf T}", "two children plus one cut edge", "independent child eigensolves", 8, "error"),
      matrixStep("split", "Q_1D_1Q_1^{§mathsf T},§ Q_2D_2Q_2^{§mathsf T}", "child spectral factorizations", "two parallel solver groups", 8, "source"),
      matrixStep("spectrum", "D=§operatorname{diag}(D_1,D_2)", "diagonal child spectra", "compact merge state", 3, "known"),
      matrixStep("diagonal-rank1", "D+§rho zz^{§mathsf T}", "diagonal matrix plus dense rank-one patch", "secular root tasks fan out by interval", 9, "known"),
    ],
    [
      matrixStep("diagonal-rank1", "D+§rho zz^{§mathsf T}", "rank-one merge matrix", "keep (D,z,ρ) implicit · no dense materialization", 4, "known"),
      matrixStep("spectrum", "D-§lambda I", "diagonal shifted system", "componentwise reciprocal evaluation", 5, "law"),
      matrixStep("vector", "q", "Cauchy-form eigenvector", "one vector per root interval", 8, "solve"),
      matrixStep("spectrum", "f(§lambda)=0", "one scalar root per bracket", "independent scalar root searches", 10, "law"),
      matrixStep("eigenvectors", "q/§lVert q§rVert_2", "normalized merge eigenvectors", "column normalization and reorthogonalization", 8, "solve"),
    ],
    [
      matrixStep("band", "TS=S§Lambda", "tridiagonal eigenvectors", "structured eigensolver output", 6, "error"),
      matrixStep("eigenvectors", "Q_HS", "back-transformed dense eigenvectors", "blocked reflector replay · GEMM-shaped", 12, "known"),
      matrixStep("eigenvectors", "Q", "final eigenvector matrix", "write dense columns to HBM", 7, "solve"),
      matrixStep("gram", "Q^{§mathsf T}Q", "orthogonality repair input", "one Newton–Schulz GEMM sequence", 12, "solve"),
      matrixStep("full", "AQ-Q§Lambda", "spectral residual matrix; orthogonality is checked separately", "GEMM, difference, and norm reduction", 12, "law"),
    ],
    [
      matrixStep("route", "e_i,d_i,s_i", "row summaries", "row-statistics and per-matrix reduction launches", 3, "source"),
      matrixStep("route", "§phi", "one batch-wide heuristic bitmask", "one Triton reduction over all matrix summaries", 2, "known"),
      matrixStep("route", "§operatorname{dispatch}(§phi)", "host-visible route boundary", "flags.item(), then an ordered Python dispatch with fallthrough", 8, "solve"),
      matrixStep("full", "AQ-Q§Lambda", "universal public output contract", "route-local checks vary · external checker is authoritative", 10, "law"),
    ],
  ],
};

// Execution semantics are deliberately separate from the algebra annotation.
// A mathematical line does not imply a kernel launch, and a kernel can fuse
// several lines. `real` means this line is represented by a launch; `fused`
// may cite its source-backed owner without inventing another launch, while a
// source-backed `pipeline` lists every verified launch stage separately.
const executionStep = {
  math: (reason) => ({ kind: "math", reason }),
  fused: (operator, workset, owner, ownerEvidence = null) => ({
    kind: "fused", operator, workset, owner, ownerEvidence,
  }),
  model: (operator, workset, note) => ({ kind: "model", operator, workset, note }),
  real: (operator, workset, evidence) => ({ kind: "real", operator, workset, evidence }),
  pipeline: (operator, stages, note, evidence = []) => ({
    kind: "pipeline", operator, stages, note, evidence,
  }),
  control: (operator, stages, note) => ({ kind: "control", operator, stages, note }),
};

const CHOLESKY_BLOCKED_SOURCE = "../cholesky/submission.py";
const QR_SOURCE = "../qr/submission.py";
const EIGH_SOURCE = "../eigh/submission.py";

const QR_N352_PANEL_EVIDENCE = {
  source: QR_SOURCE,
  line: 5009,
  route: "_n352_mega_inplace · first 128-column panel",
  owner: "qr2_mega_n352_p0",
  launch: "grid = (2 × batch, 1, 1)",
  cta: "512 threads · 16 warps · 91,648 B shared memory",
  tile: "352 × 128 panel; one matrix is split across two CTAs",
  coordinates: "blockIdx.x encodes batch and the panel half",
};

const QR_N352_T_EVIDENCE = {
  source: QR_SOURCE,
  line: 5022,
  route: "_n352_mega_inplace · compact-WY construction",
  launch: "grid = (2 × batch, 1, 1)",
  cta: "512 threads · 16 warps · 36,864 B shared memory",
  tile: "one 64 × 64 diagonal block of the 128 × 128 apply-oriented T_apply; bmm/baddbmm fills the cross block afterward",
  coordinates: "blockIdx.x = 2 × batch_id + 64-column block_id",
};

const QR_N352_TAIL_EVIDENCE = {
  source: QR_SOURCE,
  line: 4995,
  route: "_n352_mega_inplace · terminal 224 × 224 square",
  owner: "qr2_n352_tail224_megakernel",
  launch: "grid = (2 × batch, 1, 1)",
  cta: "448 threads · 14 warps · 103,040 B shared memory",
  tile: "one terminal 224 × 224 square split across a two-CTA cluster",
  coordinates: "blockIdx.x encodes batch and the 112-column cluster half",
};

const QR_N1024_PARENT_T_EVIDENCE = {
  source: QR_SOURCE,
  line: 8600,
  route: "_n1024_recursive_pair96 · 96 + 96 parent composition",
  owner: "qr2_n1024_rhh_t192",
  launch: "grid = (batch, 4, 1)",
  cta: "256 threads · 8 warps",
  tile: "four 96 × 96 quadrants of one 192 × 192 apply-oriented parent T",
  coordinates: "blockIdx = (batch_id, parent_quadrant, 0)",
};

const QR_N4096_GUARD_EVIDENCE = {
  source: QR_SOURCE,
  line: 7781,
  route: "_is_n4096_caqr_safe · pre-dispatch sampled profile gate",
  owner: "qr2_n4096_caqr_safe",
  launch: "cache miss: grid = (batch=2, 1, 1); unchanged-tensor cache hit launches nothing",
  cta: "256 threads · 8 warps",
  tile: "64 regular index positions; six input loads per position reduce to seven aggregate statistics",
  coordinates: "blockIdx.x = batch matrix; threads stride over 64 samples",
};

const QR_N4096_CHOL_EVIDENCE = {
  source: QR_SOURCE,
  line: 7241,
  route: "_caqr_factor_panel64 · n = 4096 CAQR route",
  launch: "grid = (batch, 1, 1)",
  cta: "256 threads · 8 warps · 32,768 B shared memory",
  tile: "one 64 × 64 Gram matrix per CTA",
  coordinates: "blockIdx.x = batch matrix",
};

const QR_N4096_QSOLVE_EVIDENCE = {
  source: QR_SOURCE,
  line: 7280,
  route: "_caqr_factor_panel64 · n = 4096 CAQR route",
  launch: "grid = (batch, ceil(rows / 16), 1)",
  cta: "256 threads · 8 warps · 33,024 B shared memory",
  tile: "16 output rows × 64 panel columns per CTA",
  coordinates: "blockIdx = (batch_id, 16-row tile_id)",
};

const EIGH_N176_REDUCE_EVIDENCE = {
  source: EIGH_SOURCE,
  line: 13612,
  route: "_e185_guarded_n176_eigh · public n = 176 route",
  owner: "e1630_reduce176_fused_conditional_scale",
  launch: "grid = (batch, 1, 1)",
  cta: "768 threads · 24 warps · 133,216 B dynamic shared memory",
  tile: "one complete 176 × 176 symmetric matrix per CTA",
  coordinates: "blockIdx.x = batch matrix",
};

const EIGH_LEAF_EVIDENCE = {
  source: EIGH_SOURCE,
  line: 4128,
  route: "_dc_leaf_solve_src · divide-and-conquer leaf solve",
  launch: "grid = (ceil(P / 8), 1, 1)",
  cta: "256 threads · 8 warps · dynamic shared memory",
  tile: "one tridiagonal leaf per warp; P leaves total",
  coordinates: "blockIdx.x owns up to eight consecutive leaf problems",
};

const EIGH_DC_PREP_EVIDENCE = {
  stage: "PREPARE D,z,ρ",
  operator: "dc_prep_kernel<PAD,ZHALF>",
  source: EIGH_SOURCE,
  line: 6590,
  route: "_dc_merge_front · secular merge preparation",
  owner: "dc_prep_kernel<PAD,ZHALF>",
  launch: "grid = (P, 1, 1)",
  cta: "128 or 256 threads · dynamic shared memory",
  tile: "one divide-and-conquer merge node per CTA",
  coordinates: "blockIdx.x = merge problem p",
};

const EIGH_MERGE_EVIDENCE = {
  stage: "ROOTS + Vchild",
  operator: "merge_build_kernel<2,1>",
  source: EIGH_SOURCE,
  line: 6636,
  route: "_dc_merge_front · secular roots and vectors",
  owner: "merge_build_kernel<2,1>",
  launch: "grid = (P, 1, 1)",
  cta: "256 threads · dynamic shared memory",
  tile: "one diagonal-plus-rank-one merge problem per CTA",
  coordinates: "blockIdx.x = merge problem p; threads cooperate over roots i",
};

const EIGH_ROUTE_EVIDENCE = [
  {
    stage: "ROW STATS",
    operator: "_e094_n1024_row_stats · N=512 instantiation",
    source: EIGH_SOURCE,
    line: 14529,
    route: "two-pass n = 512 statistics subpipeline",
    launch: "grid = (ceil(batch × 512 / 16),)",
    cta: "num_warps = 8 · 256 threads",
    tile: "16 complete matrix rows × 512 columns per Triton program",
    coordinates: "program_id(0) selects a 16-row group across the batch",
  },
  {
    stage: "MATRIX STATS",
    operator: "_e094_n1024_matrix_stats · N=512 instantiation",
    source: EIGH_SOURCE,
    line: 14529,
    route: "two-pass n = 512 statistics subpipeline",
    launch: "grid = (batch,)",
    cta: "num_warps = 8 · 256 threads",
    tile: "one five-scalar feature vector per input matrix",
    coordinates: "program_id(0) = batch matrix",
  },
  {
    stage: "ROUTE FLAGS",
    operator: "_e154_n512_route_flags",
    source: EIGH_SOURCE,
    line: 14535,
    route: "n = 512 host-visible route gate",
    launch: "grid = (1,)",
    cta: "num_warps = 4 · 128 threads",
    tile: "one batch-wide route bitmask",
    coordinates: "one Triton program reduces matrix statistics and four direct off-diagonal probes",
  },
];

const EXECUTION_STEP_MAPS = {
  cholesky: [
    [
      executionStep.math("Product expansion used to derive the recurrence; no launch is implied."),
      executionStep.fused("DOT + REDUCE", "warp", "POTRF / factor kernel"),
      executionStep.fused("PIVOT SQRT + CHECK", "scalar", "POTRF / factor kernel"),
      executionStep.fused("COLUMN NORMALIZE", "one-d", "POTRF or panel kernel"),
    ],
    [
      executionStep.math("A block partition is notation, not device work."),
      executionStep.model("POTRF", "scalar", "Reference block operator; production routes may fuse it with the panel solve."),
      executionStep.model("TRSM", "one-d", "Independent row tiles after the diagonal block is ready."),
      executionStep.model("SYRK", "triangular", "Logical lower-triangular output-tile domain."),
    ],
    [
      executionStep.real("_tile_potrf_kernel", "scalar", {
        source: CHOLESKY_BLOCKED_SOURCE,
        line: 4690,
        route: "_blocked_cholesky",
        launch: "grid = (batch,)",
        cta: "4 warps",
        tile: "32 × 32 diagonal tile",
        coordinates: "blockIdx.x = batch matrix; one diagonal tile is current",
      }),
      executionStep.real("_panel_trsm_kernel", "one-d", {
        source: CHOLESKY_BLOCKED_SOURCE,
        line: 4695,
        route: "_blocked_cholesky",
        launch: "grid = (ceil(remaining / 32), batch)",
        cta: "4 warps",
        tile: "32 × 32 panel tile",
        coordinates: "blockIdx = (panel_row_tile, batch_id)",
      }),
      executionStep.real("_trailing_update_kernel", "triangular", {
        source: CHOLESKY_BLOCKED_SOURCE,
        line: 4697,
        route: "_blocked_cholesky",
        launch: "grid = (u², batch), upper tiles masked",
        cta: "8 warps",
        tile: "32 × 32 output tile",
        coordinates: "blockIdx.x flattens (row_tile, col_tile); row_tile ≥ col_tile",
      }),
      executionStep.real("_trailing_update_kernel", "two-d", {
        source: CHOLESKY_BLOCKED_SOURCE,
        line: 4697,
        route: "_blocked_cholesky",
        launch: "grid = (u², batch), (row,col) flattened",
        cta: "8 warps",
        tile: "32 × 32 output tile",
        coordinates: "blockIdx = (flattened row_tile,col_tile, batch_id)",
      }),
    ],
    [
      executionStep.model("TRSM", "one-d", "Algebraic panel solve; the concrete route chooses direct TRSM or inverse-plus-GEMM."),
      executionStep.fused("SMALL TRIANGULAR INVERSE", "scalar", "panel owner CTA"),
      executionStep.model("GEMM", "two-d", "Inverse reuse turns the panel solve into output-tile work."),
      executionStep.model("SYRK / GEMM", "triangular", "Same Schur complement on the logical lower triangle."),
    ],
    [
      executionStep.pipeline("RESIDUAL", ["GEMM", "SUBTRACT", "NORM"], "A certificate pipeline, not one kernel."),
      executionStep.math("The Fréchet differential is an analysis identity."),
      executionStep.fused("ENTRY CORRECTION", "one-d", "refinement kernel"),
      executionStep.pipeline("REFINEMENT", ["CORRECT", "REBUILD", "CERTIFY"], "Correction and remeasurement require ordered stages."),
    ],
    [
      executionStep.model("PACK / LOAD", "one-d", "Logical traffic operation; exact packing is route-specific."),
      executionStep.model("RESIDUAL UPDATE", "two-d", "Algorithmic tile model pending route-specific source binding."),
      executionStep.pipeline("RECONSTRUCTION CERTIFICATE", ["MATMUL", "DIFFERENCE", "REDUCE"], "Multiple operations produce one scalar certificate."),
      executionStep.math("The acceptance predicate consumes certificates; it is not itself a kernel."),
    ],
  ],
  qr: [
    [
      executionStep.fused(
        "NORM + STABLE RAW CHORD",
        "warp",
        "qr2_mega_n352_p0 · first panel owner",
        QR_N352_PANEL_EVIDENCE,
      ),
      executionStep.fused(
        "NORMALIZED PACKED v",
        "one-d",
        "qr2_mega_n352_p0 · first panel owner",
        QR_N352_PANEL_EVIDENCE,
      ),
      executionStep.fused(
        "NORMALIZED τ",
        "scalar",
        "qr2_mega_n352_p0 · tail-zero branch included",
        QR_N352_PANEL_EVIDENCE,
      ),
      executionStep.model("REFLECTOR APPLY + ORTHOGONALITY", "one-d", "The apply is real work; HᵀH=I is its proof obligation, not a separate launch."),
    ],
    [
      executionStep.math("Factorization notation; it names the ordered product but launches nothing."),
      executionStep.fused(
        "REFLECTOR CHAIN",
        "scalar",
        "qr2_mega_n352_p0 · panel-resident recurrence",
        QR_N352_PANEL_EVIDENCE,
      ),
      executionStep.math("R is the resulting structure, not a separate operation."),
      executionStep.fused(
        "COMPACT (R, V, τ) STORE",
        "one-d",
        "qr2_mega_n352_p0 · panel output epilogue",
        QR_N352_PANEL_EVIDENCE,
      ),
    ],
    [
      executionStep.math("Compact-WY is a representation identity."),
      executionStep.model("COMPACT-T RECURRENCE", "scalar", "Specialized builders form diagonal blocks; library bmm/baddbmm completes cross blocks."),
      executionStep.model("VᵀC → T_apply·", "two-d", "The real n=352 route uses library matmuls; no fixed CUDA backend symbol or grid is claimed."),
      executionStep.model("GEMM: C − VW", "two-d", "Second wide blocked update."),
    ],
    [
      executionStep.math("Definition of the first reflector group."),
      executionStep.math("Definition of the dependent second reflector group."),
      executionStep.model("PANEL PACK", "one-d", "Stores reflector normals; it may be fused with panel construction."),
      executionStep.fused(
        "PARENT T QUADRANT ASSEMBLY",
        "scalar",
        "qr2_n1024_rhh_t192 · after cross Gram and two library bmm operations",
        QR_N1024_PARENT_T_EVIDENCE,
      ),
    ],
    [
      executionStep.real("qr2_mega_n352_p0", "one-d", QR_N352_PANEL_EVIDENCE),
      executionStep.model("FP16 GRAM + T_apply BUILD", "scalar", "Library Gram has FP32 accumulation/output; a specialized kernel plus bmm/baddbmm completes T_apply."),
      executionStep.model("PROJECT → COUPLE → LIFT", "two-d", "Three explicit library matmul calls; backend CUDA symbols and grids are intentionally not invented."),
      executionStep.real("qr2_n352_tail224_megakernel", "scalar", QR_N352_TAIL_EVIDENCE),
    ],
    [
      executionStep.real("qr2_n4096_caqr_safe", "scalar", QR_N4096_GUARD_EVIDENCE),
      executionStep.model("GRAM GEMM + κ² RISK", "two-d", "The Gram is real work after guard pass; κ² is mathematical analysis, not another launch."),
      executionStep.real("qr2_n4096_cholesky64_upper", "scalar", QR_N4096_CHOL_EVIDENCE),
      executionStep.math("Qₚ=XR⁻¹ and QₚᵀQₚ=I explain the internal basis; the source owner also reconstructs compact factors."),
      executionStep.real("qr2_n4096_fused_qsolve_reconstruct", "one-d", QR_N4096_QSOLVE_EVIDENCE),
    ],
  ],
  eigh: [
    [
      executionStep.math("Symmetry is an input contract, not a launch."),
      executionStep.math("The eigen-equation states correctness; evaluating its residual is a separate certificate."),
      executionStep.math("Orthonormality is an invariant; checking it is a separate operation."),
      executionStep.pipeline("SPECTRAL CERTIFICATE", ["AQ", "QΛ", "DIFFERENCE", "REDUCE"], "Residual evaluation is a multi-operation check."),
    ],
    [
      executionStep.fused(
        "HOUSEHOLDER GENERATION",
        "warp",
        "e1630_reduce176_fused_conditional_scale",
        EIGH_N176_REDUCE_EVIDENCE,
      ),
      executionStep.real("e1630_reduce176_fused_conditional_scale", "scalar", EIGH_N176_REDUCE_EVIDENCE),
      executionStep.math("Similarity preserves eigenvalues; this line is a proof."),
      executionStep.fused(
        "TRIDIAGONAL d,e STORE",
        "one-d",
        "e1630_reduce176_fused_conditional_scale · reducer epilogue",
        EIGH_N176_REDUCE_EVIDENCE,
      ),
    ],
    [
      executionStep.math("Divide-and-conquer partition identity."),
      executionStep.real("steqr_bisect_kernel<N,8,true>", "one-d", EIGH_LEAF_EVIDENCE),
      executionStep.fused(
        "MERGE STATE PACK",
        "one-d",
        "dc_prep_kernel<PAD,ZHALF>",
        EIGH_DC_PREP_EVIDENCE,
      ),
      executionStep.pipeline(
        "SECULAR MERGE",
        ["PREPARE D,z,ρ", "SOLVE ROOTS + BUILD Vchild"],
        "The source route uses one preparation CTA and one merge CTA per divide-and-conquer node.",
        [EIGH_DC_PREP_EVIDENCE, EIGH_MERGE_EVIDENCE],
      ),
    ],
    [
      executionStep.math("Rank-one eigenproblem statement; no dense matrix is materialized."),
      executionStep.fused(
        "SHIFTED RECIPROCAL",
        "one-d",
        "merge_build_kernel<2,1> · secular evaluator",
        EIGH_MERGE_EVIDENCE,
      ),
      executionStep.fused(
        "CAUCHY VECTOR",
        "one-d",
        "merge_build_kernel<2,1> · eigenvector builder",
        EIGH_MERGE_EVIDENCE,
      ),
      executionStep.real("merge_build_kernel<2,1>", "one-d", EIGH_MERGE_EVIDENCE),
      executionStep.model("NORMALIZE / REORTHOGONALIZE", "one-d", "Column work plus reductions for clustered roots."),
    ],
    [
      executionStep.pipeline("TRIDIAGONAL EIGENSOLVE", ["ROOTS", "VECTORS", "SORT"], "Structured solver output, not one universal kernel."),
      executionStep.model("BACKTRANSFORM", "two-d", "Blocked reflector replay / matrix multiply."),
      executionStep.fused("OUTPUT STORE", "one-d", "backtransform epilogue"),
      executionStep.pipeline("ORTHOGONALITY REPAIR", ["QᵀQ", "3I − QᵀQ", "Q UPDATE"], "Newton–Schulz is a GEMM sequence."),
      executionStep.pipeline("FINAL CERTIFICATE", ["RESIDUAL", "ORTHOGONALITY", "REDUCE"], "Multiple checks feed the acceptance gate."),
    ],
    [
      executionStep.pipeline(
        "SOURCE-BACKED FEATURE PROBE",
        ["ROW FEATURES", "MATRIX FEATURES", "ROUTE FLAGS"],
        "The n=512 dispatcher runs three Triton launches, then flags.item() makes the bitmask host-visible for Python dispatch.",
        EIGH_ROUTE_EVIDENCE,
      ),
      executionStep.control("HOST-VISIBLE ROUTE GATE", ["DEVICE FLAGS", "flags.item()", "PYTHON BRANCH"], "The current n=512 route reads one scalar back to the host before selecting a specialist."),
      executionStep.control("ORDERED ROUTE DISPATCH", ["BIT TEST", "GUARDED ATTEMPT", "GENERAL FALLTHROUGH"], "Python evaluates source-ordered branches; the clustered attempt may decline and continue to the general path."),
      executionStep.math("The public residual, orthogonality, ordering, and finiteness contract is universal; internal certificate launches are route-specific."),
    ],
  ],
};

const SOURCE_EVIDENCE_FIELDS = ["source", "line", "route", "launch", "cta", "tile", "coordinates"];

function assertSourceEvidence(evidence, location) {
  SOURCE_EVIDENCE_FIELDS.forEach((field) => {
    if (!evidence?.[field]) throw new Error(`${location}: missing source evidence field ${field}`);
  });
}

function validateTutorialSchemas() {
  const allowedKinds = new Set(["math", "fused", "model", "real", "pipeline", "control"]);
  let totalSteps = 0;
  Object.keys(EXECUTION_STEP_MAPS).forEach((algorithm) => {
    const executionChapters = EXECUTION_STEP_MAPS[algorithm];
    const matrixChapters = MATRIX_STEP_MAPS[algorithm];
    const mathChapters = TUTORIAL_MATH[algorithm];
    const tutorial = TUTORIALS[algorithm];
    if (!tutorial.question || tutorial.framing?.length !== 3) {
      throw new Error(`${algorithm}: incomplete core-problem framing`);
    }
    if (STORIES[algorithm]?.length !== 5) {
      throw new Error(`${algorithm}: the scientific story must contain exactly five causal beats`);
    }
    const microscope = window.KERNEL_MICROSCOPES?.[algorithm];
    if (!microscope || microscope.phases?.length !== 5) {
      throw new Error(`${algorithm}: expected one five-phase source-backed kernel microscope`);
    }
    ["kernel", "definitionUrl", "launchUrl", "routeUrl"].forEach((field) => {
      if (!microscope[field]) throw new Error(`${algorithm} kernel microscope: missing ${field}`);
    });
    microscope.phases.forEach((phase, phaseIndex) => {
      ["short", "question", "title", "summary", "math", "ownership", "movement", "advance", "code"].forEach((field) => {
        if (!phase[field]) throw new Error(`${algorithm} kernel microscope phase ${phaseIndex + 1}: missing ${field}`);
      });
    });
    if (executionChapters.length !== matrixChapters.length || executionChapters.length !== mathChapters.length) {
      throw new Error(`${algorithm}: chapter-count mismatch across execution, matrix, and math schemas`);
    }
    executionChapters.forEach((chapter, chapterIndex) => {
      if (chapter.length !== matrixChapters[chapterIndex].length || chapter.length !== mathChapters[chapterIndex].length) {
        throw new Error(`${algorithm} chapter ${chapterIndex + 1}: step-count mismatch`);
      }
      chapter.forEach((step, stepIndex) => {
        totalSteps += 1;
        const location = `${algorithm} chapter ${chapterIndex + 1}, step ${stepIndex + 1}`;
        if (!allowedKinds.has(step.kind)) throw new Error(`${location}: unknown execution kind ${step.kind}`);
        if (step.kind === "real") assertSourceEvidence(step.evidence, location);
        if (step.ownerEvidence) assertSourceEvidence(step.ownerEvidence, `${location} owner`);
        if (step.evidence instanceof Array && step.evidence.length) {
          if (step.kind !== "pipeline" || step.evidence.length !== step.stages.length) {
            throw new Error(`${location}: source pipeline stages and evidence must have equal length`);
          }
          step.evidence.forEach((evidence, evidenceIndex) => {
            assertSourceEvidence(evidence, `${location} launch ${evidenceIndex + 1}`);
            if (!evidence.stage || !evidence.operator) {
              throw new Error(`${location} launch ${evidenceIndex + 1}: missing stage or operator`);
            }
          });
        }
        const snapshot = window.MatrixWorkedStates?.get(algorithm, chapterIndex, stepIndex);
        if (!snapshot) throw new Error(`${location}: missing worked matrix/data state`);
        if (snapshot.kind === "descriptor") {
          if (!snapshot.descriptor?.length) throw new Error(`${location}: empty data-object descriptor`);
        } else if (
          snapshot.values?.length !== 6 ||
          snapshot.values.some((row) => row.length !== 6)
        ) {
          throw new Error(`${location}: worked state must be a 6 × 6 matrix`);
        }
      });
    });
  });
  if (totalSteps !== 75) throw new Error(`Expected 75 explicitly mapped derivation steps; found ${totalSteps}`);
}

// A blue mark locates the entries used in the selected step. Gray marks
// supporting data. When the whole array is the subject, keep it unshaded.
function matrixCellRole(region, row, column, value, tile) {
  const pivot = 2;
  if (tile) return value === tile ? "focus" : "";
  switch (region) {
    case "entry": return row === 4 && column === pivot ? "focus" : "";
    case "row-history":
      if (row !== pivot) return "";
      return column < pivot ? "focus" : column === pivot ? "secondary" : "";
    case "pivot": return row === pivot && column === pivot ? "focus" : "";
    case "column":
      if (column !== pivot) return "";
      return row > pivot ? "focus" : row === pivot ? "secondary" : "";
    case "partition": return column < 2 ? (row < 2 ? "focus" : "secondary") : "";
    case "block00": return row < 2 && column < 2 ? "focus" : "";
    case "block10": return column < 2 ? (row >= 2 ? "focus" : "secondary") : "";
    case "trailing": return column < 2 ? "secondary" : row >= 2 ? "focus" : "";
    case "spectrum": case "gram": case "diagonal-rank1": return row === column ? "focus" : "";
    case "history": return column < 2 ? "focus" : "";
    case "tail": return row > 0 ? "focus" : "secondary";
    case "first-entry": case "zero-column": case "upper-progress": return row === 0 ? "focus" : "";
    case "upper": return row <= column ? "focus" : "";
    case "packed": return row <= column ? "focus" : "secondary";
    case "wy-panel": return row >= column ? "focus" : "";
    case "panel-vt": return column >= 4 ? "focus" : "";
    case "symmetric": return (row === 1 && column === 3) || (row === 3 && column === 1) ? "focus" : "";
    case "band": return Math.abs(row - column) <= 1 ? "focus" : "";
    case "split": return (row < 3) === (column < 3) ? "focus" : "";
    case "split-edge": return (row === 2 && column === 3) || (row === 3 && column === 2) ? "focus" : "";
    default: return "";
  }
}

const EXECUTION_KIND_COPY = {
  math: ["MATH ONLY", "NO DEVICE LAUNCH"],
  fused: ["FUSED PRIMITIVE", "INSIDE AN OWNER KERNEL"],
  model: ["ALGORITHMIC OPERATOR", "NOT SOURCE-BOUND"],
  real: ["SOURCE-BACKED KERNEL", "REAL LAUNCH SITE"],
  pipeline: ["MULTI-OP PIPELINE", "ORDERED STAGES"],
  control: ["CONTROL / DEPENDENCY", "NOT COMPUTE OCCUPANCY"],
};

const WORKSET_COPY = {
  none: "NO CTA WORKSET",
  scalar: "ONE OWNER CTA PER PROBLEM",
  "panel-halves": "TWO PANEL-HALF CTAS PER MATRIX",
  warp: "32 PHYSICAL WARP LANES",
  "one-d": "ONE LOGICAL GRID AXIS",
  "two-d": "TWO LOGICAL TILE AXES",
  triangular: "TRIANGULAR TILE DOMAIN r ≥ c",
};

function executionEvidenceFor(execution) {
  return execution.evidence || execution.ownerEvidence || null;
}

function executionCoordinateCopy(execution) {
  const evidence = executionEvidenceFor(execution);
  if (Array.isArray(evidence)) return "Each source stage defines its own launch coordinates below.";
  if (evidence?.coordinates) return evidence.coordinates;
  if (execution.workset === "warp") return "lane_id ∈ {0,…,31} inside one warp; these are physical lanes.";
  if (execution.workset === "scalar") return "One logical owner task; the source-bound CTA shape is intentionally unspecified.";
  if (execution.workset === "panel-halves") return "blockIdx.x = 2p + h, where p is the matrix and h ∈ {0,1} is the panel half.";
  if (execution.workset === "one-d") return "t indexes independent logical work items; it is not an SM identifier or a claimed CTA count.";
  if (execution.workset === "two-d") return "(r,c) indexes logical output tiles; concrete blockIdx mapping is route-specific.";
  if (execution.workset === "triangular") return "(r,c) indexes logical tiles with r ≥ c; masked cells do not execute this operator.";
  return "No device coordinate is created by this line.";
}

function executionGridMarkup(workset, execution) {
  if (workset === "panel-halves") {
    return (
      '<div class="execution-grid execution-grid-panel-halves" style="--work-columns:2" ' +
        'aria-label="two source-backed panel-half CTAs for one matrix">' +
        '<i><span>p · half 0</span></i><i><span>p · half 1</span></i>' +
      "</div>"
    );
  }
  if (workset === "scalar") {
    const evidence = executionEvidenceFor(execution);
    const ownedObject = evidence?.tile || "one complete problem";
    return (
      '<div class="execution-grid execution-grid-scalar" style="--work-columns:1">' +
        '<i><span class="execution-grid-owner">OWNER CTA · p</span>' +
          '<strong>' + richMath(ownedObject) + '</strong>' +
          '<small>one launch coordinate → one owned mathematical object</small></i>' +
      "</div>"
    );
  }
  if (workset === "warp") {
    const lanes = Array.from(
      { length: 32 },
      (_, lane) => '<i><span>' + lane + "</span></i>",
    ).join("");
    return '<div class="execution-grid execution-grid-warp" style="--work-columns:16" aria-label="all 32 physical lanes in one warp">' + lanes + "</div>";
  }
  if (workset === "one-d") {
    const coordinates = ["x=0", "x=1", "x=2", "…", "x=Gₓ−2", "x=Gₓ−1"];
    const cells = coordinates
      .map((coordinate) => (
        '<i class="' + (coordinate === "…" ? "is-ellipsis" : "") + '"><span>' + coordinate + "</span></i>"
      ))
      .join("");
    return (
      '<div class="execution-grid execution-grid-one-d" style="--work-columns:6" ' +
        'aria-label="symbolic samples from the actual one-dimensional work grid; not a CTA count">' +
        cells +
      "</div>"
    );
  }
  const axes = ["0", "1", "…", "u−2", "u−1"];
  const columns = axes.length;
  const cells = axes.flatMap((row, rowIndex) => axes.map((column, columnIndex) => {
    const masked = workset === "triangular" && columnIndex > rowIndex ? " is-masked" : "";
    const ellipsis = row === "…" || column === "…" ? " is-ellipsis" : "";
    return '<i class="' + masked + ellipsis + '"><span>(' + row + "," + column + ")</span></i>";
  })).join("");
  return (
    '<div class="execution-grid execution-grid-' + workset + '" style="--work-columns:' + columns + '">' +
      cells +
    "</div>"
  );
}

function executionResourceMarkup(execution) {
  const evidence = executionEvidenceFor(execution);
  if (Array.isArray(evidence) || !evidence || !["real", "fused"].includes(execution.kind)) return "";
  const explicitWarps = evidence.cta.match(/(\d+)\s+warps?/i)?.[1];
  const threads = evidence.cta.match(/(\d+)\s+threads?/i)?.[1];
  const warpCount = Number(explicitWarps || (threads ? Number(threads) / 32 : 0));
  const displayedWarpCount = Number.isInteger(warpCount) ? Math.min(warpCount, 4) : 0;
  const warpCells = displayedWarpCount > 0
    ? Array.from({ length: displayedWarpCount }, (_, index) => {
      if (warpCount > 4 && index === 3) return '<i><span>… W' + (warpCount - 1) + "</span></i>";
      return '<i><span>W' + index + "</span></i>";
    }).join("")
    : '<i class="is-symbolic"><span>route-sized</span></i>';
  const shared = evidence.cta.match(/([\d,]+\s+B shared memory|dynamic shared memory)/i)?.[1]
    || "not stated at this launch site";
  const ctaShape = threads
    ? threads + " threads · " + (warpCount || "?") + " warps"
    : evidence.cta;
  return (
    '<div class="execution-launch-anatomy">' +
      '<div class="execution-resource-cta"><span>CTA THREAD GROUP</span><b>' + richMath(ctaShape) + "</b>" +
        '<div class="execution-warp-strip" style="--warp-columns:' + Math.min(displayedWarpCount || 1, 4) + '">' + warpCells + "</div>" +
      "</div>" +
      '<div><span>ON-CHIP STORAGE</span><b>' + richMath(shared) + "</b><small>Only launch-site evidence is shown; no occupancy is inferred.</small></div>" +
      '<div><span>OWNED DATA</span><b>' + richMath(evidence.tile) + "</b><small>" + richMath(evidence.coordinates) + "</small></div>" +
    "</div>"
  );
}

function executionWorkMarkup(execution) {
  if (execution.kind === "math") {
    return (
      '<div class="execution-math-only">' +
        '<div><span>SEMANTIC ROLE</span><b>DERIVATION / INVARIANT</b></div>' +
        '<div><span>CUDA EFFECT</span><strong>0</strong><b>KERNEL LAUNCHES</b></div>' +
        "<p>" + richMath(execution.reason) + "</p>" +
      "</div>"
    );
  }
  if (execution.kind === "pipeline" || execution.kind === "control") {
    const sourceEvidence = Array.isArray(execution.evidence) ? execution.evidence : [];
    const stages = execution.stages
      .map((stage, index) => {
        const evidence = sourceEvidence[index];
        const sourceDetail = evidence
          ? '<small>' + sourceIdentifierMarkup(evidence.operator) + '</small><em>' + richMath(evidence.launch) +
            '</em><em>' + richMath(evidence.cta) + '</em><em class="execution-stage-tile">' +
            richMath(evidence.tile) + '</em><em class="execution-stage-coordinate">' +
            richMath(evidence.coordinates) + "</em>"
          : "";
        return (
          '<div class="' + (evidence ? "is-source-backed" : "") + '"><span>' +
            String(index + 1).padStart(2, "0") + (evidence ? " · SOURCE" : "") + '</span><b>' +
            richMath(stage) + "</b>" + sourceDetail + "</div>"
        );
      })
      .join("");
    return '<div class="execution-pipeline">' + stages + "</div>";
  }
  if (execution.kind === "fused") {
    return (
      '<div class="execution-fused-owner">' +
        '<div><span>OWNER KERNEL</span><b>' +
          (execution.ownerEvidence ? sourceIdentifierMarkup(execution.owner) : richMath(execution.owner)) + "</b></div>" +
        '<div><span>IN-KERNEL WORKSET</span><b>' + WORKSET_COPY[execution.workset] + "</b></div>" +
        executionGridMarkup(execution.workset, execution) +
      "</div>"
    );
  }
  const evidence = executionEvidenceFor(execution);
  const launchCopy = !Array.isArray(evidence) && evidence?.launch
    ? evidence.launch
    : "SYMBOLIC INDEX SPACE · SOURCE GRID NOT CLAIMED";
  return (
    '<div class="execution-work-domain">' +
      '<header><span>CUDA WORK GRID</span><b>' + richMath(launchCopy) + "</b></header>" +
      '<div class="execution-workset-label"><span>DOMAIN</span><b>' + WORKSET_COPY[execution.workset] + "</b></div>" +
      executionGridMarkup(execution.workset, execution) +
      '<div class="execution-work-meta"><span>COORDINATE MEANING</span><b>' +
        richMath(executionCoordinateCopy(execution)) + "</b></div>" +
    "</div>"
  );
}

function executionVisualMarkup(annotation, execution) {
  const [kindLabel, defaultQualifier] = EXECUTION_KIND_COPY[execution.kind];
  const kindQualifier = execution.kind === "pipeline"
    ? (execution.evidence?.length
      ? execution.evidence.length + " VERIFIED LAUNCH SITES"
      : "ORDERED MODEL · NOT SOURCE-BOUND")
    : defaultQualifier;
  const operator = execution.operator || "DERIVATION / INVARIANT";
  const detail = execution.note || annotation.gpu;
  const operatorCopy = execution.kind === "real"
    ? sourceIdentifierMarkup(operator)
    : richMath(operator);
  const operatorMarkup = execution.kind === "math"
    ? ""
    : '<div class="execution-operator"><span>OPERATION</span><strong>' + operatorCopy + "</strong></div>";
  return (
    '<section class="execution-map execution-kind-' + execution.kind + " matrix-map-" + annotation.tone + '">' +
      "<header><span>" + kindLabel + "</span><b>" + kindQualifier + "</b></header>" +
      operatorMarkup +
      executionWorkMarkup(execution) +
      executionResourceMarkup(execution) +
      (execution.kind === "math" ? "" : '<p class="execution-note">' + richMath(detail) + "</p>") +
    "</section>"
  );
}

function executionEvidenceMarkup(annotation, execution) {
  if (execution.kind === "math") return "";
  const [kindLabel] = EXECUTION_KIND_COPY[execution.kind];
  const rows = [];
  const sourceLink = (evidence, label) => (
    '<a href="' + evidence.source + "#L" + evidence.line + '">' +
      sourceIdentifierMarkup(label) + " · " + evidence.source.replace("../", "") + ":" + evidence.line +
    "</a>"
  );
  if (execution.kind === "real") {
    const evidence = execution.evidence;
    rows.push(["ROUTE", evidence.route]);
    rows.push(["SYMBOL", execution.operator]);
    const details = rows
      .map(([label, value]) => '<div><dt>' + label + "</dt><dd>" +
        (label === "SYMBOL" ? sourceIdentifierMarkup(value) : richMath(value)) + "</dd></div>")
      .join("");
    return (
      '<section class="execution-evidence matrix-map-' + annotation.tone + '">' +
        "<header><span>SOURCE EVIDENCE</span><b>VERIFIED LAUNCH SITE</b></header>" +
        "<dl>" + details + "</dl>" +
        sourceLink(evidence, evidence.route) +
      "</section>"
    );
  }
  if (execution.kind === "fused") {
    rows.push(["STATUS", "no separate launch"]);
    rows.push(["OWNER", execution.owner]);
    if (execution.ownerEvidence) {
      const evidence = execution.ownerEvidence;
      rows.length = 0;
      rows.push(["ROUTE", evidence.route]);
      rows.push(["OWNER", evidence.owner || execution.owner]);
      const details = rows
        .map(([label, value]) => '<div><dt>' + label + "</dt><dd>" +
          (label === "OWNER" ? sourceIdentifierMarkup(value) : richMath(value)) + "</dd></div>")
        .join("");
      return (
        '<section class="execution-evidence matrix-map-' + annotation.tone + '">' +
          "<header><span>SOURCE-BACKED OWNER</span><b>FUSED · NO SEPARATE LAUNCH</b></header>" +
          "<dl>" + details + "</dl>" +
          sourceLink(evidence, evidence.route) +
        "</section>"
      );
    }
  } else if (execution.kind === "model") {
    rows.push(["STATUS", "algorithmic operator"]);
    rows.push(["EVIDENCE", "source binding pending"]);
  } else if (execution.kind === "pipeline" && execution.evidence?.length) {
    const stages = execution.evidence.map((evidence, index) => (
      '<article class="execution-source-stage">' +
        '<header><span>' + String(index + 1).padStart(2, "0") + " · " + richMath(evidence.stage || "LAUNCH") +
        '</span><b>' + sourceIdentifierMarkup(evidence.operator || evidence.owner) + "</b></header>" +
        sourceLink(evidence, evidence.route) +
      "</article>"
    )).join("");
    return (
      '<section class="execution-evidence execution-evidence-pipeline matrix-map-' + annotation.tone + '">' +
        '<header><span>SOURCE PIPELINE</span><b>' + execution.evidence.length + " VERIFIED LAUNCHES</b></header>" +
        '<div class="execution-source-stages">' + stages + "</div>" +
      "</section>"
    );
  } else {
    rows.push(["STATUS", execution.kind === "control" ? "control path" : "ordered algorithmic operations"]);
    rows.push([execution.kind === "control" ? "BOUNDARY" : "EVIDENCE", execution.kind === "control"
      ? execution.note
      : "The dependency boundary is explicit; production launch symbols are not claimed for this route."]);
  }
  const details = rows
    .map(([label, value]) => '<div><dt>' + label + "</dt><dd>" + richMath(value) + "</dd></div>")
    .join("");
  return (
    '<section class="execution-evidence matrix-map-' + annotation.tone + '">' +
      "<header><span>EXECUTION STATUS</span><b>" + kindLabel + "</b></header>" +
      "<dl>" + details + "</dl>" +
    "</section>"
  );
}

function escapeMarkup(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function kernelMatrixCellClass(algorithm, mode, row, column, rows, columns) {
  const classes = ["kernel-matrix-cell"];
  if (algorithm === "cholesky") {
    if (column > row) return classes.concat("is-masked").join(" ");
    classes.push("is-lower");
    const history = column < 5;
    const output = row >= 7 && row <= 12 && column >= 5 && column <= 9;
    if (history) classes.push("is-history");
    if (output) classes.push("is-output");
    if (mode === "history" && history) classes.push("is-hot");
    if (["tile", "owner", "accumulate", "write"].includes(mode) && output) classes.push("is-hot");
    if (mode === "write" && output) classes.push("is-written");
  } else if (algorithm === "qr") {
    classes.push(column < columns / 2 ? "is-rank-zero" : "is-rank-one");
    if (mode === "panel") classes.push("is-hot");
    if (mode === "owner" && (column === 3 || column === 11)) classes.push("is-hot");
    if (mode === "lane" && column === 3 && row % 3 === 1) classes.push("is-hot");
    if (mode === "reflector" && column === 3 && row >= 3) classes.push("is-hot");
    if (mode === "write" && column < 8) classes.push("is-written");
  } else {
    if (column > row) return classes.concat("is-masked").join(" ");
    classes.push("is-lower");
    const panel = column >= 3 && column <= 4 && row >= column;
    const trailing = column >= 5 && row >= 5;
    if (mode === "resident" || mode === "data") classes.push(panel ? "is-hot" : "is-resident");
    if (mode === "panel" && panel) classes.push("is-hot");
    if (mode === "update" && trailing) classes.push("is-hot");
    if (mode === "write" && (row === column || row === column + 1)) classes.push("is-written");
  }
  return classes.join(" ");
}

function kernelMatrixAnnotations(algorithm) {
  if (algorithm === "cholesky") {
    return (
      '<span class="kernel-matrix-callout is-history-note">packed history <b>L[:, 0:9984)</b></span>' +
      '<span class="kernel-matrix-callout is-output-note">program output <b>L[r₀:r₀+128, c₀:c₀+248)</b></span>'
    );
  }
  if (algorithm === "qr") {
    return (
      '<span class="kernel-matrix-callout is-rank-zero-note">CTA rank 0 <b>64 columns</b></span>' +
      '<span class="kernel-matrix-callout is-rank-one-note">CTA rank 1 <b>64 columns</b></span>'
    );
  }
  return (
    '<span class="kernel-matrix-callout is-resident-note">resident lower triangle <b>A[176×180 padded]</b></span>' +
    '<span class="kernel-matrix-callout is-panel-note">current panel <b>V,W · width 4</b></span>'
  );
}

function kernelMatrixMarkup(algorithm, mode) {
  const microscope = window.KERNEL_MICROSCOPES[algorithm];
  const { rows, columns } = microscope.matrix;
  let cells = "";
  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < columns; column += 1) {
      cells += '<i class="' + kernelMatrixCellClass(algorithm, mode, row, column, rows, columns) +
        '" title="logical cell (' + row + ", " + column + ')"></i>';
    }
  }
  return (
    '<div class="kernel-matrix-heading"><div><strong>' +
      escapeMarkup(microscope.matrix.title) + '</strong></div><p>' + escapeMarkup(microscope.matrix.subtitle) + "</p></div>" +
    '<div class="kernel-matrix-frame kernel-matrix-' + algorithm + '" style="--matrix-columns:' + columns + ';--matrix-rows:' + rows + '">' +
      '<span class="kernel-matrix-axis is-column-axis">' + escapeMarkup(microscope.matrix.columnLabel) + "</span>" +
      '<span class="kernel-matrix-axis is-row-axis">' + escapeMarkup(microscope.matrix.rowLabel) + "</span>" +
      '<div class="kernel-matrix-grid" role="img" aria-label="' + escapeMarkup(microscope.matrix.title) + '">' + cells + "</div>" +
      kernelMatrixAnnotations(algorithm) +
    "</div>"
  );
}

function kernelWarpChips(count, owner, selectedIndex = -1, firstWarp = 0) {
  return Array.from({ length: count }, (_, index) => (
    '<i data-kernel-warp="' + owner + (index === selectedIndex ? " selected" : "") + '">' +
      "W" + (index + firstWarp) + "</i>"
  )).join("");
}

function kernelOwnerMarkup(algorithm) {
  if (algorithm === "cholesky") {
    return (
      '<div class="kernel-owner-diagram kernel-owner-cholesky">' +
        '<article class="kernel-cta-card"><header><span>ONE SOFTWARE CTA</span><strong>256 threads · 8 warps</strong></header>' +
          '<div class="kernel-warp-group is-consumer"><div><b>CONSUMERS</b><span>tid 0–127</span></div>' + kernelWarpChips(4, "consumer") + "</div>" +
          '<div class="kernel-warp-group is-producer"><div><b>PRODUCERS</b><span>tid 128–255</span></div>' + kernelWarpChips(4, "producer", -1, 4) + "</div>" +
        "</article>" +
      "</div>"
    );
  }
  if (algorithm === "qr") {
    return (
      '<div class="kernel-owner-diagram kernel-owner-qr">' +
        '<article class="kernel-cta-card is-rank-zero"><header><span>CLUSTER RANK 0</span><strong>columns 0–63</strong></header>' +
          '<div class="kernel-warp-grid">' + kernelWarpChips(16, "rank0", 5) + "</div>" +
        "</article>" +
        '<div class="kernel-dsm-bridge" data-kernel-node="dsm ready"><span>DSM</span><b>4-reflector leaf</b><small>TMA + mbarrier</small></div>' +
        '<article class="kernel-cta-card is-rank-one"><header><span>CLUSTER RANK 1</span><strong>columns 64–127</strong></header>' +
          '<div class="kernel-warp-grid">' + kernelWarpChips(16, "rank1", 5) + "</div>" +
        "</article>" +
        '<aside class="kernel-lane-map"><span>SELECTED WARP · 4 COLUMNS</span><div>' +
          Array.from({ length: 8 }, (_, index) => '<i data-kernel-warp="selected">lanes ' + (index * 4) + "–" + (index * 4 + 3) + "</i>").join("") +
          '</div><p>lane ℓ owns rows ℓ, 32+ℓ, …, 320+ℓ</p></aside>' +
      "</div>"
    );
  }
  return (
    '<div class="kernel-owner-diagram kernel-owner-eigh">' +
      '<article class="kernel-cta-card"><header><span>ONE MATRIX · ONE CTA</span><strong>768 threads · 24 warps</strong></header>' +
        '<div class="kernel-eigh-warp-zero" data-kernel-warp="warp0"><b>W0</b><span>next reflector · norm · v</span></div>' +
        '<div class="kernel-worker-warps"><div><b>W1–W23</b><span>A·v · reductions · paired update</span></div>' +
          Array.from({ length: 23 }, (_, index) => '<i data-kernel-warp="workers all">W' + (index + 1) + "</i>").join("") +
        "</div>" +
      "</article>" +
    "</div>"
  );
}

function kernelMemoryNode(id, role, label, detail) {
  return '<div class="kernel-memory-node is-' + role + '" data-kernel-node="' + id + '"><span>' +
    label + "</span><strong>" + detail + "</strong></div>";
}

function kernelMemoryMarkup(algorithm) {
  let nodes = "";
  let sync = "";
  let off = "";
  if (algorithm === "cholesky") {
    nodes = [
      kernelMemoryNode("hbm-in", "gmem", "GLOBAL", "packed FP4 history"),
      kernelMemoryNode("producer smem", "smem", "TMA + SMEM", "A/B · stage 0 ↔ 1"),
      kernelMemoryNode("tensor consumer", "compute", "TENSOR CORE", "tcgen05 MXF4"),
      kernelMemoryNode("tmem", "tmem", "TMEM", "FP32 · 128×256"),
      kernelMemoryNode("register", "register", "REG FILE", "4 × 128×64 slices"),
      kernelMemoryNode("output", "gmem", "GLOBAL", "FP32 L + FP4 cache"),
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">↓</span>');
    sync = '<div data-kernel-node="ready" class="kernel-sync-token"><b>READY[s, parity]</b><span>TMA bytes are visible</span></div>' +
      '<div data-kernel-node="empty" class="kernel-sync-token"><b>EMPTY[s, parity]</b><span>tcgen05 commit permits reuse</span></div>';
  } else if (algorithm === "qr") {
    nodes = [
      kernelMemoryNode("hbm-in", "gmem", "GLOBAL", "352×128 panel"),
      kernelMemoryNode("register", "register", "REG FILE", "11×4 values / thread"),
      kernelMemoryNode("smem rank0", "smem", "SHARED", "V leaf + τ"),
      kernelMemoryNode("dsm", "smem", "REMOTE DSM", "rank 1 leaf"),
      kernelMemoryNode("simt rank1", "compute", "SIMT", "shuffle + FP32 FMA"),
      kernelMemoryNode("output", "gmem", "GLOBAL", "H + τ + V"),
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">↓</span>');
    sync = '<div data-kernel-node="ready" class="kernel-sync-token"><b>LEAF MBARRIER</b><span>4×352 values + 4 τ complete</span></div>' +
      '<div class="kernel-sync-token"><b>BOUNDARY</b><span>Gram/T/apply are later operations</span></div>';
    off = '<div class="kernel-inactive-units"><span>TENSOR CORE <b>NOT USED IN THIS PANEL KERNEL</b></span><span>TMEM <b>NOT USED</b></span></div>';
  } else {
    nodes = [
      kernelMemoryNode("hbm-in", "gmem", "GLOBAL", "symmetric A"),
      kernelMemoryNode("smem warp0 workers", "smem", "SHARED", "A · V · W · x · scratch"),
      kernelMemoryNode("register", "register", "REG FILE", "FMA + reduction partials"),
      kernelMemoryNode("simt", "compute", "SIMT", "FP32 FMA + shuffle"),
      kernelMemoryNode("output", "gmem", "GLOBAL", "d · e · saved V"),
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">↓</span>');
    sync = '<div data-kernel-node="ready" class="kernel-sync-token"><b>PANEL BARRIER</b><span>4-reflector update is visible</span></div>' +
      '<div class="kernel-sync-token"><b>ROUTE BOUNDARY</b><span>solver and WY replay launch later</span></div>';
    off = '<div class="kernel-inactive-units"><span>TENSOR CORE <b>OFF</b></span><span>TMA <b>OFF</b></span><span>TMEM <b>OFF</b></span></div>';
  }
  return (
    '<section class="kernel-memory-diagram"><header><span>Memory and compute</span></header>' +
      '<div class="kernel-memory-flow">' + nodes + "</div>" +
      '<div class="kernel-sync-row">' + sync + "</div>" + off +
      '<div class="kernel-hardware-legend">' + kernelLegendMarkup(window.KERNEL_MICROSCOPES[algorithm]) + "</div>" +
    "</section>"
  );
}

function kernelFactRailMarkup(microscope) {
  return microscope.facts.map(([label, value]) => (
    '<div><dt>' + escapeMarkup(label) + '</dt><dd>' + escapeMarkup(value) + "</dd></div>"
  )).join("");
}

function kernelRouteMarkup(microscope) {
  return microscope.route.map(([index, title, detail, selected]) => (
    '<li class="' + (selected ? "is-selected" : "") + '"><span>' + index + '</span><div><strong>' +
      escapeMarkup(title) + '</strong><small>' + escapeMarkup(detail) + "</small></div></li>"
  )).join("");
}

function kernelLegendMarkup(microscope) {
  return microscope.legend.map(([tone, label]) => (
    '<span class="is-' + tone + '"><i></i>' + escapeMarkup(label) + "</span>"
  )).join("");
}

function selectedKernelCasesMarkup(algorithm) {
  const microscope = window.KERNEL_MICROSCOPES[algorithm];
  const phaseButtons = microscope.phases.map((phase, index) => `
    <button type="button" role="tab" id="phase-${index}" data-kernel-phase="${index}" aria-controls="phase-view">
      <span>0${index + 1}</span>${escapeMarkup(phase.short)}
    </button>`).join("");
  return `
    <section id="kernel-focus" class="kernel-focus" data-kernel-algorithm="${algorithm}">
      <header class="kernel-focus-header">
        <span class="section-label">Kernel explorer</span>
        <h2>${microscope.thesis}</h2>
        <p>${microscope.intro}</p>
      </header>
      <details class="kernel-launch">
        <summary>Launch configuration and route</summary>
        <p>${microscope.caseLabel}</p>
        <code>${sourceIdentifierMarkup(microscope.kernel)}</code>
        <ol class="kernel-route-strip" aria-label="Production route">${kernelRouteMarkup(microscope)}</ol>
        <dl class="kernel-fact-rail">${kernelFactRailMarkup(microscope)}</dl>
      </details>
      <article class="kernel-microscope">
        <div class="kernel-phase-tabs" role="tablist" aria-label="Kernel phases">${phaseButtons}</div>
        <div class="kernel-microscope-body" id="phase-view" role="tabpanel" tabindex="0">
          <div class="kernel-phase-detail">
            <div id="kernel-phase-question"></div>
            <h3 id="kernel-phase-title"></h3>
            <p id="kernel-phase-summary"></p>
            <div id="kernel-phase-math" class="kernel-phase-math"></div>
            <pre id="kernel-phase-code" aria-label="Condensed source excerpt"><code></code></pre>
            <details class="phase-notes">
              <summary>Thread and memory details</summary>
              <dl class="kernel-phase-facts">
                <div><dt>Thread ownership</dt><dd id="kernel-phase-ownership"></dd></div>
                <div><dt>Data movement</dt><dd id="kernel-phase-movement"></dd></div>
                <div><dt>Synchronization</dt><dd id="kernel-phase-advance"></dd></div>
              </dl>
            </details>
          </div>
          <div class="kernel-stage">
            <section id="kernel-matrix-zone" class="kernel-matrix-zone"></section>
            <section class="kernel-owner-zone">${kernelOwnerMarkup(algorithm)}</section>
            ${kernelMemoryMarkup(algorithm)}
            <button type="button" id="all-diagrams" aria-expanded="false">Show all diagrams</button>
          </div>
        </div>
        <footer class="kernel-microscope-footer">
          <p>The diagrams show how the source assigns work. Measuring occupancy, bandwidth or time requires a GPU trace.</p>
          <nav aria-label="Kernel source">
            <a href="${microscope.definitionUrl}" target="_blank" rel="noreferrer">${escapeMarkup(microscope.definitionLabel)}</a>
            <a href="${microscope.launchUrl}" target="_blank" rel="noreferrer">${escapeMarkup(microscope.launchLabel)}</a>
            <a href="${microscope.routeUrl}" target="_blank" rel="noreferrer">${escapeMarkup(microscope.routeLabel)}</a>
          </nav>
        </footer>
      </article>
    </section>`;
}

function renderKernelMicroscopePhase(algorithm, index, typeset = true) {
  const root = document.querySelector("#kernel-focus");
  const microscope = window.KERNEL_MICROSCOPES?.[algorithm];
  const phase = microscope?.phases[index];
  if (!root || !phase) return;
  root.dataset.kernelPhaseIndex = String(index);
  root.querySelectorAll("[data-kernel-phase]").forEach((button) => {
    const selected = Number(button.dataset.kernelPhase) === index;
    button.classList.toggle("is-active", selected);
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  $("phase-view").setAttribute("aria-labelledby", "phase-" + index);
  root.querySelector("#kernel-phase-question").textContent = phase.question;
  root.querySelector("#kernel-phase-title").textContent = phase.title;
  root.querySelector("#kernel-phase-summary").textContent = phase.summary;
  root.querySelector("#kernel-phase-ownership").textContent = phase.ownership;
  root.querySelector("#kernel-phase-movement").textContent = phase.movement;
  root.querySelector("#kernel-phase-advance").textContent = phase.advance;
  root.querySelector("#kernel-phase-code code").textContent = phase.code;
  root.querySelector("#kernel-matrix-zone").innerHTML = kernelMatrixMarkup(algorithm, phase.matrixMode);
  root.querySelectorAll("[data-kernel-node]").forEach((element) => {
    const roles = element.dataset.kernelNode.split(/\s+/);
    element.classList.toggle("is-active", roles.some((role) => phase.activeNodes.includes(role)));
  });
  root.querySelectorAll("[data-kernel-warp]").forEach((element) => {
    const roles = element.dataset.kernelWarp.split(/\s+/);
    element.classList.toggle("is-active", roles.some((role) => phase.activeWarps.includes(role)));
  });
  const formula = root.querySelector("#kernel-phase-math");
  if (window.MathJax?.typesetClear) window.MathJax.typesetClear([formula]);
  formula.innerHTML = mathMarkup(phase.math, escapeMarkup(phase.fallback));
  if (typeset) {
    const panel = $("phase-view");
    loadTypesetter().then(() => queueMathTypeset(panel));
  }
}

function initializeKernelMicroscope(algorithm) {
  const root = document.querySelector("#kernel-focus");
  if (!root) return;
  const buttons = [...root.querySelectorAll("[data-kernel-phase]")];
  buttons.forEach((button) => {
    button.onclick = () => renderKernelMicroscopePhase(algorithm, Number(button.dataset.kernelPhase));
    button.onkeydown = (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      const current = Number(button.dataset.kernelPhase);
      const next = event.key === "Home" ? 0
        : event.key === "End" ? buttons.length - 1
          : (current + (event.key === "ArrowRight" ? 1 : -1) + buttons.length) % buttons.length;
      buttons[next].focus();
      renderKernelMicroscopePhase(algorithm, next);
    };
  });
  const expand = $("all-diagrams");
  expand.onclick = () => {
    const expanded = root.classList.toggle("is-expanded");
    expand.setAttribute("aria-expanded", String(expanded));
    expand.textContent = expanded ? "Show current diagram" : "Show all diagrams";
  };
  renderKernelMicroscopePhase(algorithm, 0, false);
}

function matrixStateGrid(snapshot, annotation, stepIndex) {
  if (snapshot.kind === "descriptor") {
    const rows = snapshot.descriptor.map(([key, value]) => `
      <div><span>${key}</span><b>${richMath(value)}</b></div>
    `).join("");
    return `
      <div class="matrix-state-visual matrix-state-visual-descriptor">
        <div class="matrix-descriptor">
          <strong>Data object</strong>
          <div>${rows}</div>
        </div>
      </div>
    `;
  }
  // The worked states share a 6 × 6 backing array. Drop padding around
  // standalone operands, but retain the coordinates of in-place updates.
  const { values } = snapshot;
  const region = snapshot.region || annotation.region;
  const standalone = ["tail", "first-entry", "vector", "zero-column", "small-block", "rect-left", "rect-top", "wy-panel", "gram"].includes(region);
  const tile = snapshot.kind === "tile" ? ["P", "T", "S", "G"][stepIndex] : null;
  const rows = values.map((_, i) => i).filter((i) =>
    !standalone || values[i].some((v) => v !== "·"));
  const columns = values[0].map((_, j) => j).filter((j) =>
    !standalone || values.some((row) => row[j] !== "·"));
  const focusedColumns = new Set();
  let maxCharacters = 0;
  let focusCount = 0;
  let hasGaps = false;
  const body = rows.map((i) => {
    const cells = columns.map((j) => {
      const value = values[i][j];
      const text = window.MatrixWorkedStates.format(value);
      maxCharacters = Math.max(maxCharacters, text.length);
      if (text === "·") {
        hasGaps = true;
        return '<td class="matrix-map-empty" aria-label="Not shown">·</td>';
      }
      const role = matrixCellRole(region, i, j, value, tile) || (text === "0" ? "zero" : "");
      if (role === "focus") {
        focusedColumns.add(j);
        focusCount++;
      }
      return `<td class="matrix-map-cell${role ? " matrix-map-" + role : ""}">${text}</td>`;
    }).join("");
    return `<tr><th scope="row" aria-label="Row ${i}">${i}</th>${cells}</tr>`;
  }).join("");
  const labels = columns.map((j) => {
    const active = focusedColumns.has(j) && focusedColumns.size < columns.length;
    return `<th scope="col" class="${active ? "is-coordinate" : ""}" aria-label="Column ${j}">${j}</th>`;
  }).join("");
  const notes = [];
  if (snapshot.kind === "numeric" && values.flat().some((n) => typeof n === "number" && !Number.isInteger(n))) notes.push("Rounded values");
  if (hasGaps) notes.push("·  Not shown");
  const field = focusCount === rows.length * columns.length ? "whole" : focusCount <= 3 ? "point" : "area";
  return `
    <div class="matrix-state-visual">
      <div class="matrix-brackets${columns.length === 1 ? " is-vector" : ""}" style="--columns:${columns.length}">
        <table class="matrix-map-grid" data-field="${field}" data-length="${maxCharacters}"
          aria-label="${escapeMarkup(snapshot.fallback)}, ${rows.length} rows by ${columns.length} columns">
          <thead><tr><td></td>${labels}</tr></thead>
          <tbody>${body}</tbody>
        </table>
      </div>
      ${notes.length ? `<div class="matrix-key">${notes.map((s) => `<span>${s}</span>`).join("")}</div>` : ""}
    </div>
  `;
}

function matrixMapMarkup(algorithm, annotation, chapterIndex, stepIndex) {
  if (!annotation) return "";
  const snapshot = window.MatrixWorkedStates?.get(algorithm, chapterIndex, stepIndex);
  if (!snapshot) {
    return `<figure class="matrix-map matrix-map-error"><header><span>CURRENT DATA STATE</span><b>STATE UNAVAILABLE</b></header></figure>`;
  }
  return `
    <figure class="matrix-map">
      <div class="matrix-state-identity">
        <div class="matrix-state-title">${mathMarkup(snapshot.tex, snapshot.fallback, true)}${snapshot.kind === "numeric" ? "" : `<b>${snapshot.badge}</b>`}</div>
        <div class="matrix-state-detail">${richMath(snapshot.detail)}</div>
      </div>
      ${matrixStateGrid(snapshot, annotation, stepIndex)}
      <figcaption>
        <div class="matrix-map-object">
          ${mathMarkup(annotation.object, escapeMarkup(storyMathFallback(annotation.object)), true)}
          <span>${richMath(annotation.label)}</span>
        </div>
      </figcaption>
    </figure>
  `;
}

const STORIES = {
  cholesky: [
    {
      label: "The goal",
      title: "Find the triangular factor",
      copy: "Start with a symmetric positive-definite matrix A. We want a lower triangular matrix L whose rows reproduce the entries of A through dot products.",
      math: "§source A=§solve L§solve L^{§mathsf T},§qquad §solve{§ell_{jj}}>0",
      cue: "The top-left entry is 9, so the first diagonal entry of L must be √9 = 3.",
    },
    {
      label: "The dependency",
      title: "Subtract the known part",
      copy: "Each diagonal entry of A is a squared row length. Earlier columns of L account for part of it. The remainder is the squared length of a perpendicular component.",
      math: "§source{a_{jj}}=§known{§sum_{k§lt j}§ell_{jk}^{2}}+§error{§text{unexplained energy}}",
      mathLines: [
        "§error{r_j^2}=§source{a_{jj}}-§known{§sum_{k§lt j}§ell_{jk}^{2}}",
        "§source{a_{jj}}=§known{§sum_{k§lt j}§ell_{jk}^{2}}+§error{r_j^2}",
      ],
      cue: "In the second row, the known entry is 1. That leaves 10 − 1² = 9.",
    },
    {
      label: "The pivot",
      title: "Take the positive root",
      copy: "The next pivot is the length of that perpendicular component. Taking the positive square root fixes its sign and makes the factor unique.",
      math: "§solve{§ell_{jj}}=§sqrt{§error{§source{a_{jj}}-§known{§sum_{k§lt j}§ell_{jk}^{2}}}}",
      cue: "Our second pivot is √9 = 3. Positive definiteness ensures each pivot is greater than zero.",
    },
    {
      label: "Parallel work",
      title: "Fill a column in parallel",
      copy: "Once the pivot is known, each row below it subtracts its own dot product and divides by the same pivot. No row needs another row’s result.",
      math: "§solve{§ell_{ij}}=§frac{§error{§source{a_{ij}}-§known{§sum_{k§lt j}§ell_{ik}§ell_{jk}}}}{§solve{§ell_{jj}}},§qquad i§gt j",
      mathLines: [
        "§error{r_{ij}}=§source{a_{ij}}-§known{§sum_{k§lt j}§ell_{ik}§ell_{jk}}",
        "§solve{§ell_{ij}}=§frac{§error{r_{ij}}}{§solve{§ell_{jj}}},§qquad i§gt j",
      ],
      cue: "A GPU can assign these rows to different threads.",
    },
    {
      label: "Blocking",
      title: "Update the remaining matrix",
      copy: "Group the completed columns into a panel. Subtract its contribution from the remaining block to get a smaller positive-definite matrix S, the Schur complement.",
      math: "§error S=§source A_{11}-§known L_{10}L_{10}^{§mathsf T}=§solve L_{11}L_{11}^{§mathsf T}",
      mathLines: [
        "§error S=§source A_{11}-§known L_{10}L_{10}^{§mathsf T}",
        "§error S=§solve L_{11}L_{11}^{§mathsf T}",
      ],
      cue: "The GPU can update many tiles of S at once using matrix multiplication.",
    },
  ],
  qr: [
    {
      label: "The goal",
      title: "Reflect a column onto an axis",
      copy: "Treat the active part of a column as a vector. Reflect it onto the first axis so only its first entry survives. Both endpoints lie on the same circle.",
      math: "§source x§longmapsto §solve §beta e_1,§qquad |§solve §beta|=§lVert §source x§rVert_2",
      cue: "The zeros we need come from a reflection that preserves length.",
    },
    {
      label: "Stability",
      title: "Choose the farther endpoint",
      copy: "The difference between the column and its target defines the mirror’s normal. Choose the sign opposite to the first entry to keep this difference large.",
      math: "§solve §beta=-§operatorname{copysign}(§lVert §source x§rVert_2,x_1),§qquad §solve u=§source x-§solve §beta e_1",
      mathLines: [
        "§solve §beta=-§operatorname{copysign}(§lVert §source x§rVert_2,x_1)",
        "§solve u=§source x-§solve §beta e_1",
      ],
      cue: "Subtracting nearby endpoints can erase significant digits.",
    },
    {
      label: "The dependency",
      title: "Build one mirror at a time",
      copy: "The first reflection clears the first column below the diagonal. It also changes the second column, which determines the next reflection.",
      math: "§known A^{(j+1)}=H_j§source A^{(j)},§qquad §source A^{(0)}=A,§quad §solve A^{(n-1)}=R",
      mathLines: [
        "§known A^{(j+1)}=H_j§source A^{(j)}",
        "§source A^{(0)}=A,§qquad §solve A^{(n-1)}=R",
      ],
      cue: "Each reflection needs the result of the previous one.",
    },
    {
      label: "Compact storage",
      title: "Combine the reflections",
      copy: "Store the reflection directions in V. Multiplying the reflections creates cross terms, which fit into a small triangular matrix T.",
      math: "§law{H_0H_1§cdots H_{b-1}}=§law{I-§solve V§solve T§solve V^{§mathsf T}}",
      cue: "Together V and T encode the whole panel in compact WY form.",
    },
    {
      label: "Parallel work",
      title: "Update the remaining columns",
      copy: "Once V and T are known, every column of C can receive the same transformation independently.",
      math: "§source C§leftarrow §source C-§solve V[§solve T^{§mathsf T}(§solve V^{§mathsf T}§source C)]",
      cue: "Two large matrix products project the columns and apply the correction. A small triangular product connects them.",
    },
  ],
  eigh: [
    {
      label: "The goal",
      title: "Find the principal directions",
      copy: "An eigenvector keeps its direction up to a scale factor when multiplied by A. That scale is its eigenvalue. For the positive-definite example shown, the axes of each level ellipse give these directions.",
      math: "§law{§mathcal R_A(x)}=§frac{x^{§mathsf T}§source A x}{x^{§mathsf T}x}",
      cue: "The Rayleigh quotient equals the eigenvalue along an eigenvector.",
    },
    {
      label: "Changing basis",
      title: "Keep the same eigenvalues",
      copy: "An orthogonal change of coordinates preserves the underlying quadratic form. Only the matrix representing it changes.",
      math: "§error{A'}=§solve H^{§mathsf T}§source A§solve H,§qquad §law{§lambda_i(A')}=§law{§lambda_i(A)}",
      mathLines: [
        "§error{A'}=§solve H^{§mathsf T}§source A§solve H",
        "§law{§lambda_i(A')}=§law{§lambda_i(A)}",
      ],
      cue: "We can use this freedom to introduce zeros one column at a time.",
    },
    {
      label: "Reduction",
      title: "Keep three diagonals",
      copy: "Apply a Householder reflection on both sides of the matrix. After n − 2 steps, only the diagonal and its two neighbors can be nonzero.",
      math: "§error T=§known{Q_H}^{§mathsf T}§source A§known{Q_H}",
      cue: "The reduced matrix T needs only linear storage.",
    },
    {
      label: "Divide and conquer",
      title: "Split the chain in two",
      copy: "Remove one link and adjust the two neighboring diagonal entries. The resulting subproblems can be solved independently.",
      math: "§known{Q_c}^{§mathsf T}§error T§known{Q_c}=§known{D+§rho zz^{§mathsf T}}",
      cue: "A rank-one update restores the removed link and diagonal contributions.",
    },
    {
      label: "The merge",
      title: "Find the roots between poles",
      copy: "After deflation, each remaining diagonal entry is a pole. For positive ρ the function increases between poles, crossing zero once in each gap and once above the last pole.",
      math: "§law{f(§lambda)}=1+§rho§sum_i§frac{z_i^2}{d_i-§lambda}=0",
      mathLines: [
        "§law{f(§lambda)}=1+§rho§sum_i§frac{z_i^2}{d_i-§lambda}",
        "§law{f(§lambda)}=0",
      ],
      cue: "Each root gives one eigenvalue and can be found independently.",
    },
  ],
};

let trace = null;
let timer = null;
let storyFrame = 0;
let mathQueue = Promise.resolve();
let renderedAlgorithm = "";

function unique(values) {
  return [...new Set(values.filter(Boolean))];
}

function event(id, kernel, tiles, dependencies = []) {
  return {
    id,
    kernel,
    tiles,
    depends_on: unique(dependencies),
    stream: "",
    start_us: 0,
    end_us: 0,
  };
}

function choleskyEvents(tileCount) {
  const events = [];
  const last = Array.from({ length: tileCount }, () =>
    Array(tileCount).fill(null),
  );

  for (let k = 0; k < tileCount; k += 1) {
    const diagonal = event(
      `potrf-${k}`,
      "POTRF",
      [[k, k]],
      [last[k][k]],
    );
    events.push(diagonal);
    last[k][k] = diagonal.id;

    const column = {};
    for (let i = k + 1; i < tileCount; i += 1) {
      const solve = event(
        `trsm-${i}-${k}`,
        "TRSM",
        [[i, k]],
        [diagonal.id, last[i][k]],
      );
      events.push(solve);
      column[i] = solve.id;
      last[i][k] = solve.id;
    }

    for (let i = k + 1; i < tileCount; i += 1) {
      const rankK = event(
        `syrk-${i}-${k}`,
        "SYRK",
        [[i, i]],
        [column[i], last[i][i]],
      );
      events.push(rankK);
      last[i][i] = rankK.id;

      for (let j = k + 1; j < i; j += 1) {
        const update = event(
          `gemm-${i}-${j}-${k}`,
          "GEMM",
          [
            [i, j],
            [j, i],
          ],
          [column[i], column[j], last[i][j]],
        );
        events.push(update);
        last[i][j] = update.id;
        last[j][i] = update.id;
      }
    }
  }
  return events;
}

function qrEvents(tileCount) {
  const events = [];
  const last = Array.from({ length: tileCount }, () =>
    Array(tileCount).fill(null),
  );

  for (let k = 0; k < tileCount; k += 1) {
    const diagonal = event(
      `geqrt-${k}`,
      "GEQRT",
      [[k, k]],
      [last[k][k]],
    );
    events.push(diagonal);
    last[k][k] = diagonal.id;

    for (let j = k + 1; j < tileCount; j += 1) {
      const rowUpdate = event(
        `larfb-${k}-${j}`,
        "LARFB",
        [[k, j]],
        [diagonal.id, last[k][j]],
      );
      events.push(rowUpdate);
      last[k][j] = rowUpdate.id;
    }

    let panelTail = diagonal.id;
    for (let i = k + 1; i < tileCount; i += 1) {
      const panel = event(
        `tsqrt-${i}-${k}`,
        "TSQRT",
        [
          [k, k],
          [i, k],
        ],
        [panelTail, last[i][k]],
      );
      events.push(panel);
      panelTail = panel.id;
      last[k][k] = panel.id;
      last[i][k] = panel.id;

      for (let j = k + 1; j < tileCount; j += 1) {
        const trailing = event(
          `ssrfb-${i}-${j}-${k}`,
          "SSRFB",
          [
            [k, j],
            [i, j],
          ],
          [panel.id, last[k][j], last[i][j]],
        );
        events.push(trailing);
        last[k][j] = trailing.id;
        last[i][j] = trailing.id;
      }
    }
  }
  return events;
}

function schedule(events, lookahead) {
  const byId = Object.fromEntries(events.map((item) => [item.id, item]));
  const lanes = lookahead
    ? ["panel", "update-0", "update-1"]
    : ["gpu"];
  const freeAt = Object.fromEntries(lanes.map((lane) => [lane, 0]));
  const panelKernels = new Set(["POTRF", "TRSM", "GEQRT", "TSQRT"]);

  for (const item of events) {
    const readyAt = Math.max(
      0,
      ...item.depends_on.map((id) => byId[id]?.end_us ?? 0),
    );
    const candidates = lookahead
      ? panelKernels.has(item.kernel)
        ? ["panel"]
        : ["update-0", "update-1"]
      : ["gpu"];
    const lane = candidates.reduce((left, right) =>
      freeAt[left] <= freeAt[right] ? left : right,
    );
    item.stream = lane;
    item.start_us = Math.max(readyAt, freeAt[lane]);
    item.end_us = item.start_us + (KERNEL_COST[item.kernel] ?? 5);
    freeAt[lane] = item.end_us;
  }
  return events;
}

function makeModelTrace() {
  const algorithm = algorithmFromLocation();
  const tileCount = Number($("tiles").value);
  if (algorithm === "eigh") {
    return {
      source: "model",
      algorithm,
      tile_count: tileCount,
      events: [],
    };
  }
  const events = algorithm === "cholesky"
    ? choleskyEvents(tileCount)
    : qrEvents(tileCount);
  return {
    source: "model",
    algorithm,
    tile_count: tileCount,
    events: schedule(events, $("lookahead").checked),
  };
}

function svgElement(name, attributes = {}, text = "") {
  const element = document.createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) {
    element.setAttribute(key, value);
  }
  element.textContent = text;
  return element;
}

function clear(element) {
  element.replaceChildren();
}

function kernelColor(kernel) {
  return COLORS[kernel] || "#d4dce7";
}

function maxTime() {
  return Math.max(1, ...trace.events.map((item) => item.end_us));
}

function cutoff() {
  return Number($("scrubber").value) * maxTime();
}

function mathMarkup(texSource, fallback, inline = false) {
  const open = inline ? "§(" : "§[";
  const close = inline ? "§)" : "§]";
  const tex = decodeTex(open + texSource + close)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
  return (
    '<span class="math-render ' + (inline ? "math-inline" : "math-display") + '">' +
      '<span class="math-fallback">' + fallback + "</span>" +
      '<span class="tex-math">' + tex + "</span>" +
    "</span>"
  );
}

function fitMathBox(element, minimumSize) {
  if (!element?.clientWidth) return;
  element.style.removeProperty("font-size");
  const initialSize = Number.parseFloat(getComputedStyle(element).fontSize);
  const available = Math.max(1, element.clientWidth - 3);
  const renderedWidth = () => {
    const svg = element.querySelector("mjx-container > svg");
    return svg ? svg.getBoundingClientRect().width : element.scrollWidth;
  };
  let contentWidth = renderedWidth();
  if (!Number.isFinite(initialSize) || contentWidth <= available + 1) {
    element.classList.remove("is-math-fitted");
    return;
  }

  let size = Math.max(minimumSize, initialSize * available / contentWidth);
  element.style.fontSize = `${size.toFixed(2)}px`;
  contentWidth = renderedWidth();
  for (let pass = 0; pass < 8 && contentWidth > available + 1 && size > minimumSize; pass += 1) {
    size = Math.max(minimumSize, size - 0.5);
    element.style.fontSize = `${size.toFixed(2)}px`;
    contentWidth = renderedWidth();
  }
  element.classList.toggle("is-math-fitted", size < initialSize - 0.25);
}

function fitDisplayedMath(scope) {
  if (!scope) return;
  requestAnimationFrame(() => {
    scope.querySelectorAll(".story-equation-line, .step-formula, .matrix-state-title, .problem-spine-equation, .kernel-phase-math").forEach((element) => fitMathBox(element, 13));
  });
}

// The cover and the benchmark charts have no TeX. Only request MathJax
// when a reader reaches the mathematics, then typeset one section at a time.
let typesetter;
function loadTypesetter() {
  if (!typesetter) {
    typesetter = new Promise((resolve) => {
      const script = document.createElement("script");
      script.src = "https://cdn.jsdelivr.net/npm/mathjax@4/tex-svg.js";
      script.onload = () => resolve(window.MathJax.startup.promise);
      script.onerror = () => resolve(false);
      document.head.append(script);
    }).catch(() => false);
  }
  return typesetter;
}

const mathObserver = new IntersectionObserver((entries, observer) => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting || !target.isConnected) continue;
    observer.unobserve(target);
    const section = target.closest(".story-player") || target;
    loadTypesetter().then((loaded) => {
      if (loaded === false || !section.isConnected) return;
      if (section.classList.contains("story-player")) queueStoryMathTypeset($("story-svg"));
      queueMathTypeset(section);
    });
  }
}, { rootMargin: "-100px 0px 0px" });

function watchMathSections() {
  mathObserver.disconnect();
  document.querySelectorAll(".story-equation, .overview, .notation-guide, .lesson, #phase-view, #implementation-card").forEach((section) => {
    mathObserver.observe(section);
  });
}

function queueMathTypeset(scope) {
  if (!scope) return;
  if (!window.MathJax?.startup?.promise) {
    fitDisplayedMath(scope);
    return;
  }
  mathQueue = mathQueue
    .catch(() => undefined)
    .then(() => window.MathJax.startup.promise)
    .then(() => {
      if (!scope.isConnected) return undefined;
      return window.MathJax.typesetPromise([scope]);
    })
    .then(() => {
      if (!scope.isConnected) return;
      scope.querySelectorAll(".math-render").forEach((element) => {
        if (element.querySelector("mjx-container")) {
          element.classList.add("is-typeset");
        }
      });
      fitDisplayedMath(scope);
    })
    .catch((error) => {
      console.warn("Math typesetting fell back to semantic HTML.", error);
    });
}

function storyShape(svg, name, attributes = {}, text = "") {
  const element = svgElement(name, attributes, text);
  svg.append(element);
  return element;
}

function storyText(svg, x, y, text, className = "story-svg-label", anchor = "start") {
  return storyShape(svg, "text", {
    x,
    y,
    class: className,
    "text-anchor": anchor,
  }, text);
}

const STORY_SUBSCRIPTS = {
  0: "₀", 1: "₁", 2: "₂", 3: "₃", 4: "₄",
  5: "₅", 6: "₆", 7: "₇", 8: "₈", 9: "₉",
  "+": "₊", "-": "₋", "(": "₍", ")": "₎",
  i: "ᵢ", j: "ⱼ", k: "ₖ", n: "ₙ", p: "ₚ", r: "ᵣ", x: "ₓ",
};

const STORY_SUPERSCRIPTS = {
  0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴",
  5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹",
  "+": "⁺", "-": "⁻", "(": "⁽", ")": "⁾",
  i: "ⁱ", j: "ʲ", k: "ᵏ", n: "ⁿ", T: "ᵀ",
};

function storyScriptFallback(value, alphabet, marker) {
  const rendered = [...value].map((character) => alphabet[character] || character).join("");
  return rendered === value ? marker + value : rendered;
}

// Plain-text labels remain readable while the optional TeX renderer loads.
// Handle only the notation used in the story and matrix callouts.
function storyMathFallback(tex) {
  const commands = {
    ell: "ℓ", beta: "β", tau: "τ", rho: "ρ", alpha: "α", phi: "φ",
    lambda: "λ", Lambda: "Λ", Delta: "Δ", sum: "∑", cdots: "⋯", cdot: "·",
    longmapsto: "⟼", longrightarrow: "⟶", leftarrow: "←", to: "→",
    lVert: "‖", rVert: "‖", lt: "<", gt: ">", ge: "≥", mid: " | ", oplus: "⊕",
    qquad: "  ", quad: " ", widehat: "̂",
  };
  let fallback = decodeTex(tex)
    .replace(/\\widehat\s*A/g, "Â")
    .replace(/\\(?:source|solve|known|error|law|mathsf|mathcal|mathrm|text|operatorname)\b\s*/g, "")
    .replace(/\\([a-zA-Z]+) */g, (match, name) => commands[name] ?? match)
    .replace(/\\[;, ]/g, " ")
    .replace(/\\\{/g, "⦃").replace(/\\\}/g, "⦄")
    .replace(/\^\{([^{}]+)\}/g, (_, value) => storyScriptFallback(value, STORY_SUPERSCRIPTS, "^"))
    .replace(/_\{([^{}]+)\}/g, (_, value) => storyScriptFallback(value, STORY_SUBSCRIPTS, "_"))
    .replace(/\^([A-Za-z0-9])/g, (_, value) => storyScriptFallback(value, STORY_SUPERSCRIPTS, "^"))
    .replace(/_([A-Za-z0-9])/g, (_, value) => storyScriptFallback(value, STORY_SUBSCRIPTS, "_"));
  for (let pass = 0; pass < 4; pass++) {
    fallback = fallback
      .replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)")
      .replace(/\\sqrt\{([^{}]+)\}/g, "√($1)")
      .replace(/\{([^{}]*)\}/g, "$1");
  }
  return fallback.replaceAll("⦃", "{").replaceAll("⦄", "}").replace(/\s+/g, " ").trim();
}

function storyMathText(
  svg,
  x,
  y,
  tex,
  className = "story-svg-symbol",
  anchor = "start",
  width = 180,
) {
  const group = svgElement("g", {
    class: "story-math-object " + className,
    "data-story-tex": decodeTex(tex),
    "data-story-x": x,
    "data-story-y": y,
    "data-story-width": width,
    "data-story-anchor": anchor,
    "aria-hidden": "true",
  });
  group.append(svgElement("text", {
    x,
    y,
    class: "story-math-fallback",
    "text-anchor": anchor,
  }, storyMathFallback(tex)));
  svg.append(group);
  return group;
}

function placeStoryMathSvg(group, mathSvg) {
  const viewBox = (mathSvg.getAttribute("viewBox") || "").trim().split(/\s+/).map(Number);
  if (viewBox.length !== 4 || viewBox.some((value) => !Number.isFinite(value))) return;
  const [minX, minY, boxWidth, boxHeight] = viewBox;
  const x = Number(group.dataset.storyX);
  const baseline = Number(group.dataset.storyY);
  const availableWidth = Math.max(1, Number(group.dataset.storyWidth) - 4);
  const fontSize = Number.parseFloat(getComputedStyle(group).fontSize) || 23;
  const scale = Math.min(fontSize * 0.94 / 1000, availableWidth / boxWidth);
  const renderedWidth = boxWidth * scale;
  const renderedHeight = boxHeight * scale;
  const anchor = group.dataset.storyAnchor;
  const left = anchor === "middle" ? x - renderedWidth / 2 : anchor === "end" ? x - renderedWidth : x;

  mathSvg.removeAttribute("style");
  mathSvg.setAttribute("x", String(left));
  mathSvg.setAttribute("y", String(baseline + minY * scale));
  mathSvg.setAttribute("width", String(renderedWidth));
  mathSvg.setAttribute("height", String(renderedHeight));
  mathSvg.setAttribute("preserveAspectRatio", "xMinYMin meet");
  mathSvg.setAttribute("class", "story-math-svg");
  mathSvg.setAttribute("aria-hidden", "true");
}

function queueStoryMathTypeset(svg) {
  const objects = [...svg.querySelectorAll(".story-math-object:not(.is-typeset)")];
  if (!objects.length || !window.MathJax?.startup?.promise) return;
  mathQueue = mathQueue
    .catch(() => undefined)
    .then(() => window.MathJax.startup.promise)
    .then(async () => {
      for (const group of objects) {
        if (!group.isConnected || group.classList.contains("is-typeset")) continue;
        const output = await window.MathJax.tex2svgPromise(group.dataset.storyTex, { display: false });
        if (!group.isConnected || group.classList.contains("is-typeset")) continue;
        const mathSvg = output.querySelector("svg")?.cloneNode(true);
        if (!mathSvg) continue;
        placeStoryMathSvg(group, mathSvg);
        group.append(mathSvg);
        group.classList.add("is-typeset");
      }
    })
    .catch((error) => {
      console.warn("Story math kept its native SVG fallback.", error);
    });
}

function storyLine(svg, x1, y1, x2, y2, className, arrow = false) {
  const attributes = { x1, y1, x2, y2, class: className };
  if (arrow) attributes["marker-end"] = "url(#story-arrow)";
  return storyShape(svg, "line", attributes);
}

function storyPath(svg, d, className) {
  return storyShape(svg, "path", { d, class: className });
}

function storyBase(svg) {
  clear(svg);
  svg.setAttribute("viewBox", "0 0 760 430");
  const defs = svgElement("defs");
  const marker = svgElement("marker", {
    id: "story-arrow",
    viewBox: "0 0 10 10",
    refX: 8.5,
    refY: 5,
    markerWidth: 7,
    markerHeight: 7,
    orient: "auto-start-reverse",
  });
  marker.append(svgElement("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "story-arrow-head" }));
  defs.append(marker);
  svg.append(defs);
  storyShape(svg, "rect", { x: 0, y: 0, width: 760, height: 430, class: "story-background" });
}

function drawCholeskyStory(svg, frame) {
  storyBase(svg);
  if (frame === 0) {
    // The leading 3 × 3 block of the same example used in chapter one.
    const input = window.MatrixWorkedStates.get("cholesky", 0, 0).values;
    const factor = window.MatrixWorkedStates.get("cholesky", 0, 3).values;
    [input, factor].forEach((matrix, side) => {
      const cx = side ? 569 : 191;
      storyMathText(svg, cx, 68, side ? "L" : "A", "story-factor-name", "middle", 120);
      storyPath(svg, `M${cx - 111} 97h-16v230h16M${cx + 111} 97h16v230h-16`, "story-brackets");
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          const x = cx + (j - 1) * 78;
          const y = 139 + i * 73;
          const zero = side && j > i;
          const pivot = i === 0 && j === 0;
          if (pivot) storyShape(svg, "rect", {
            x: x - 33, y: y - 33, width: 66, height: 66, class: "story-pivot",
          });
          storyText(svg, x, y + 13, zero ? "0" : String(matrix[i][j]),
            "story-number" + (pivot ? " is-pivot" : zero ? " is-zero" : ""), "middle");
        }
      }
      storyText(svg, cx, 383, side ? "Lower triangular" : "Symmetric input", "story-factor-label", "middle");
    });
    storyLine(svg, 342, 212, 418, 212, "story-solve story-vector story-draw", true);
    return;
  }

  if (frame === 1 || frame === 2) {
    const origin = [120, 340];
    const projection = [430, 340];
    const vector = [430, 92];
    storyLine(svg, 75, 340, 650, 340, "story-axis");
    storyLine(svg, 120, 380, 120, 55, "story-axis");
    storyLine(svg, origin[0], origin[1], vector[0], vector[1], "story-source story-vector story-draw", true);
    storyLine(svg, origin[0], origin[1], projection[0], projection[1], "story-known story-thick story-draw");
    storyLine(svg, projection[0], projection[1], vector[0], vector[1], "story-error story-thick story-draw");
    storyShape(svg, "path", { d: "M410 340 L410 320 L430 320", class: "story-right-angle" });
    storyText(svg, 274, 372, "already explained", "story-svg-label story-known", "middle");
    storyText(svg, 449, 224, "unexplained", "story-svg-label story-error");
    storyMathText(svg, 280, 282, "§lVert g_j§rVert_2=§sqrt{a_{jj}}", "story-svg-symbol story-source", "middle", 220);
    storyText(svg, 590, 93, frame === 1 ? "old span" : "new length", "story-svg-kicker", "middle");
    if (frame === 1) {
      storyShape(svg, "rect", { x: 520, y: 118, width: 142, height: 56, class: "story-note-box story-known-box" });
      storyMathText(svg, 591, 135, "§sum_{k§lt j}§ell_{jk}^2", "story-svg-symbol story-known", "middle", 134);
      storyText(svg, 591, 168, "known energy", "story-svg-caption", "middle");
    } else {
      storyShape(svg, "circle", { cx: vector[0], cy: vector[1], r: 10, class: "story-solve-fill story-pulse" });
      storyShape(svg, "rect", { x: 515, y: 116, width: 164, height: 78, class: "story-note-box story-solve-box" });
      storyMathText(svg, 597, 135, "§ell_{jj}", "story-svg-symbol story-solve", "middle", 100);
      storyText(svg, 597, 178, "= √ residual energy", "story-svg-caption", "middle");
    }
    return;
  }

  if (frame === 3) {
    const origin = [130, 350];
    storyLine(svg, 80, 350, 470, 350, "story-axis");
    storyLine(svg, 130, 382, 130, 55, "story-solve story-thick story-draw", true);
    storyText(svg, 151, 73, "new direction j", "story-svg-label story-solve");
    [
      [285, 131, "i = j+1"],
      [365, 208, "i = j+2"],
      [430, 285, "i = j+3"],
    ].forEach(([x, y, label], index) => {
      storyLine(svg, origin[0], origin[1], x, y, "story-source story-vector story-draw", true);
      storyLine(svg, x + 8, y, 507, y, "story-known story-projection story-draw", true);
      storyShape(svg, "circle", { cx: x, cy: y, r: 6, class: "story-solve-fill story-pulse", style: "animation-delay:" + index * 120 + "ms" });
      storyMathText(svg, x + 10, y - 12, label, "story-svg-caption", "start", 100);
    });
    storyText(svg, 605, 69, "parallel frontier", "story-svg-title", "middle");
    [0, 1, 2].forEach((index) => {
      storyShape(svg, "rect", { x: 520, y: 105 + index * 77, width: 170, height: 53, class: "story-gpu-row" });
      storyShape(svg, "rect", { x: 520, y: 105 + index * 77, width: 10, height: 53, class: "story-solve-fill" });
      storyText(svg, 550, 128 + index * 77, "row " + (index + 1), "story-svg-caption");
      storyMathText(svg, 669, 139 + index * 77, "§ell_{ij}", "story-svg-symbol story-solve", "end", 90);
    });
    storyText(svg, 605, 360, "pivot known → rows independent", "story-svg-caption", "middle");
    return;
  }

  storyText(svg, 205, 55, "Solved columns", "story-svg-title", "middle");
  storyText(svg, 585, 55, "Schur complement", "story-svg-title", "middle");
  for (let row = 0; row < 6; row += 1) {
    for (let column = 0; column < 6; column += 1) {
      const x = 80 + column * 43;
      const y = 90 + row * 43;
      const isPanel = column < 2 && row >= column;
      const isTrailing = row >= 2 && column >= 2 && row >= column;
      storyShape(svg, "rect", {
        x, y, width: 39, height: 39,
        class: "story-matrix-cell " + (isPanel ? "story-known-cell" : isTrailing ? "story-error-cell" : "story-zero-cell"),
      });
    }
  }
  storyMathText(svg, 123, 372, "L_{10}", "story-svg-symbol story-known", "middle", 80);
  storyLine(svg, 352, 210, 437, 210, "story-solve story-draw", true);
  storyMathText(svg, 394, 183, "-L_{10}L_{10}^{§mathsf T}", "story-svg-symbol story-solve", "middle", 180);
  for (let row = 0; row < 4; row += 1) {
    for (let column = 0; column < 4; column += 1) {
      storyShape(svg, "rect", {
        x: 490 + column * 47,
        y: 116 + row * 47,
        width: 43,
        height: 43,
        class: "story-matrix-cell " + (row >= column ? "story-solve-cell" : "story-zero-cell"),
      });
    }
  }
  storyMathText(svg, 584, 345, "S=A_{11}-L_{10}L_{10}^{§mathsf T}", "story-svg-equation story-law", "middle", 270);
  storyText(svg, 584, 383, "Independent tiles", "story-svg-caption", "middle");
}

function drawQrStory(svg, frame) {
  storyBase(svg);
  if (frame === 0 || frame === 1) {
    const origin = [325, 230];
    const x = [430, 105];
    const farTarget = [155, 230];
    const nearTarget = [495, 230];
    storyLine(svg, 95, 230, 570, 230, "story-axis");
    storyLine(svg, 325, 390, 325, 50, "story-axis");
    storyShape(svg, "circle", { cx: origin[0], cy: origin[1], r: 163, class: "story-orbit" });
    storyLine(svg, origin[0], origin[1], x[0], x[1], "story-source story-vector story-draw", true);
    storyMathText(svg, x[0] + 13, x[1] - 5, "x", "story-svg-symbol story-source", "start", 56);
    if (frame === 0) {
      storyLine(svg, origin[0], origin[1], farTarget[0], farTarget[1], "story-solve story-vector story-draw", true);
      storyMathText(svg, farTarget[0] - 15, farTarget[1] - 22, "§beta e_1", "story-svg-symbol story-solve", "end", 100);
      storyPath(svg, "M430 105 A163 163 0 0 0 155 230", "story-law story-orbit-arc story-draw");
      storyMathText(svg, 636, 180, "§lVert x§rVert_2=|§beta|", "story-svg-equation", "middle", 210);
      storyText(svg, 636, 105, "orthogonal", "story-svg-kicker", "middle");
      storyText(svg, 636, 130, "means length-preserving", "story-svg-caption", "middle");
      return;
    }
    storyLine(svg, origin[0], origin[1], farTarget[0], farTarget[1], "story-solve story-vector story-draw", true);
    storyLine(svg, origin[0], origin[1], nearTarget[0], nearTarget[1], "story-error story-vector", true);
    storyLine(svg, x[0], x[1], farTarget[0], farTarget[1], "story-known story-chord story-draw", true);
    storyLine(svg, x[0], x[1], nearTarget[0], nearTarget[1], "story-error story-short-chord");
    storyMathText(svg, farTarget[0] - 15, farTarget[1] - 22, "-§lVert x§rVert_2e_1", "story-svg-caption story-solve", "end", 145);
    storyMathText(svg, nearTarget[0] + 40, nearTarget[1] - 35, "+§lVert x§rVert_2e_1", "story-svg-caption story-error", "start", 155);
    storyText(svg, 490, 281, "short chord", "story-svg-label story-error", "middle");
    storyText(svg, 490, 313, "cancellation", "story-svg-caption", "middle");
    storyText(svg, 224, 281, "long chord", "story-svg-label story-solve", "middle");
    storyText(svg, 224, 313, "stable normal", "story-svg-caption", "middle");
    storyMathText(svg, 620, 145, "§beta=-§operatorname{copysign}(§lVert x§rVert_2,x_1)", "story-svg-equation story-law", "middle", 280);
    return;
  }

  if (frame === 2) {
    storyText(svg, 380, 50, "Each step fixes one row", "story-svg-title", "middle");
    const origins = [58, 284, 510];
    origins.forEach((x0, stage) => {
      for (let row = 0; row < 4; row += 1) {
        for (let column = 0; column < 4; column += 1) {
          const finished = row < stage;
          const zeroed = column < stage && row > column;
          const active = column === stage && row >= stage;
          storyShape(svg, "rect", {
            x: x0 + column * 38,
            y: 102 + row * 45,
            width: 34,
            height: 41,
            class: "story-matrix-cell " + (zeroed ? "story-zero-cell" : active ? "story-error-cell" : finished ? "story-law-cell" : ""),
          });
        }
      }
      storyMathText(svg, x0 + 72, 315, stage === 0 ? "A" : "A^{(" + stage + ")}", "story-svg-symbol", "middle", 90);
      if (stage < 2) {
        storyLine(svg, x0 + 158, 190, x0 + 214, 190, "story-solve story-draw", true);
        storyMathText(svg, x0 + 186, 165, "H_" + stage, "story-svg-symbol story-solve", "middle", 65);
      }
    });
    storyText(svg, 130, 354, "Column 0", "story-svg-caption story-error", "middle");
    storyText(svg, 356, 354, "Column 1", "story-svg-caption story-error", "middle");
    storyText(svg, 582, 354, "Column 2", "story-svg-caption story-error", "middle");
    storyMathText(svg, 380, 405, "H_{j+1}§;§text{depends on}§;H_jA^{(j)}", "story-svg-equation story-known", "middle", 320);
    return;
  }

  if (frame === 3) {
    storyShape(svg, "rect", { x: 60, y: 112, width: 178, height: 130, class: "story-note-box story-source-box" });
    storyShape(svg, "rect", { x: 291, y: 112, width: 178, height: 130, class: "story-note-box story-known-box" });
    storyShape(svg, "rect", { x: 522, y: 112, width: 178, height: 130, class: "story-note-box story-solve-box" });
    storyMathText(svg, 149, 161, "H_0H_1§cdots H_{b-1}", "story-svg-symbol story-source", "middle", 170);
    storyText(svg, 149, 205, "ordered mirrors", "story-svg-caption", "middle");
    storyLine(svg, 242, 177, 282, 177, "story-known story-draw", true);
    storyMathText(svg, 380, 160, "V=[v_0§;v_1§;§cdots]", "story-svg-symbol story-known", "middle", 160);
    storyMathText(svg, 380, 205, "T§;§text{stores cross-terms}", "story-svg-caption story-known", "middle", 170);
    storyLine(svg, 473, 177, 513, 177, "story-solve story-draw", true);
    storyMathText(svg, 611, 161, "I-VTV^{§mathsf T}", "story-svg-symbol story-solve", "middle", 150);
    storyText(svg, 611, 205, "same exact motion", "story-svg-caption", "middle");
    storyMathText(svg, 380, 315, "H_0H_1=I-§tau_0v_0v_0^{§mathsf T}-§tau_1v_1v_1^{§mathsf T}+§known{§text{cross-term}}", "story-svg-equation", "middle", 610);
    storyText(svg, 380, 375, "T stores the interactions between reflections", "story-svg-caption", "middle");
    return;
  }

  storyText(svg, 116, 58, "trailing columns C", "story-svg-title", "middle");
  for (let i = 0; i < 7; i += 1) {
    for (let j = 0; j < 5; j += 1) {
      storyShape(svg, "rect", {
        x: 45 + j * 29,
        y: 82 + i * 36,
        width: 25,
        height: 32,
        class: "story-matrix-cell " + (j < 2 ? "story-source-cell" : ""),
      });
    }
  }
  const boxes = [
    [244, "VᵀC", "PROJECT", "story-known-box"],
    [397, "Tᵀ(·)", "COUPLE", "story-law-box"],
    [550, "V(·)", "LIFT", "story-solve-box"],
  ];
  boxes.forEach(([x, equation, label, role], index) => {
    storyShape(svg, "rect", { x, y: 145, width: 118, height: 92, rx: 4, class: "story-note-box " + role });
    storyText(svg, x + 59, 180, label, "story-svg-kicker", "middle");
    const boxMath = index === 0 ? "V^{§mathsf T}C" : index === 1 ? "T^{§mathsf T}(§cdot)" : "V(§cdot)";
    storyMathText(svg, x + 59, 211, boxMath, "story-svg-symbol", "middle", 100);
    if (index < boxes.length - 1) {
      storyLine(svg, x + 119, 191, boxes[index + 1][0] - 9, 191, "story-solve story-draw", true);
    }
  });
  storyLine(svg, 193, 191, 235, 191, "story-source story-draw", true);
  storyMathText(svg, 455, 305, "C§leftarrow C-V[T^{§mathsf T}(V^{§mathsf T}C)]", "story-svg-equation story-law", "middle", 350);
  storyText(svg, 455, 344, "one geometric motion · two wide multiplies · one tiny coupling", "story-svg-caption", "middle");
}

function drawEighMatrix(svg, x0, y0, tridiagonal) {
  const n = 7;
  const cell = 29;
  for (let row = 0; row < n; row += 1) {
    for (let column = 0; column < n; column += 1) {
      const active = tridiagonal
        ? Math.abs(row - column) <= 1
        : true;
      storyShape(svg, "rect", {
        x: x0 + column * cell,
        y: y0 + row * cell,
        width: cell - 3,
        height: cell - 3,
        class: "story-heat-cell " + (active ? (row === column ? "story-law-cell" : "story-source-cell") : "story-zero-cell"),
      });
    }
  }
}

function drawEighStory(svg, frame) {
  storyBase(svg);
  if (frame === 0 || frame === 1) {
    const center = [320, 220];
    storyLine(svg, 80, center[1], 590, center[1], "story-axis");
    storyLine(svg, center[0], 390, center[0], 40, "story-axis");
    storyShape(svg, "ellipse", {
      cx: center[0],
      cy: center[1],
      rx: 190,
      ry: 92,
      transform: "rotate(-28 320 220)",
      class: "story-law story-ellipse story-draw",
    });
    storyLine(svg, 155, 310, 485, 130, "story-solve story-principal-axis");
    storyLine(svg, 276, 139, 364, 301, "story-solve story-principal-axis");
    storyMathText(svg, 492, 121, "q_1", "story-svg-symbol story-solve", "start", 60);
    storyMathText(svg, 373, 314, "q_2", "story-svg-symbol story-solve", "start", 60);
    if (frame === 0) {
      storyLine(svg, center[0], center[1], 438, 82, "story-source story-vector story-draw", true);
      storyMathText(svg, 452, 79, "x", "story-svg-symbol story-source", "start", 52);
      storyMathText(svg, 624, 99, "x^{§mathsf T}Ax", "story-svg-title", "middle", 150);
      storyText(svg, 624, 149, "height along x", "story-svg-caption", "middle");
      storyText(svg, 624, 184, "principal axes", "story-svg-label story-solve", "middle");
      storyText(svg, 624, 220, "= eigenvectors", "story-svg-caption", "middle");
    } else {
      storyLine(svg, center[0], center[1], 529, center[1], "story-source story-frame-axis", true);
      storyLine(svg, center[0], center[1], center[0], 56, "story-source story-frame-axis", true);
      storyPath(svg, "M398 220 A78 78 0 0 0 387 181", "story-known story-angle story-draw");
      storyText(svg, 430, 198, "rotate basis", "story-svg-caption story-known");
      storyText(svg, 623, 99, "same ellipse", "story-svg-title", "middle");
      storyText(svg, 623, 129, "new coordinates", "story-svg-caption", "middle");
      storyMathText(svg, 623, 186, "§lambda_1,§lambda_2§;§text{ unchanged}", "story-svg-label story-law", "middle", 210);
    }
    return;
  }

  if (frame === 2) {
    storyText(svg, 169, 61, "dense coupling", "story-svg-title", "middle");
    drawEighMatrix(svg, 68, 88, false);
    storyLine(svg, 292, 190, 436, 190, "story-solve story-draw", true);
    storyMathText(svg, 364, 169, "H^{§mathsf T}(§cdot)H", "story-svg-symbol story-solve", "middle", 160);
    storyText(svg, 364, 226, "same spectrum", "story-svg-caption story-law", "middle");
    storyText(svg, 590, 61, "nearest neighbors", "story-svg-title", "middle");
    drawEighMatrix(svg, 489, 88, true);
    storyMathText(svg, 590, 326, "A§longrightarrow T", "story-svg-equation", "middle", 150);
    storyMathText(svg, 590, 358, "O(n^2)§;§text{entries}§longrightarrow O(n)", "story-svg-caption", "middle", 230);
    return;
  }

  if (frame === 3) {
    storyText(svg, 380, 55, "tridiagonal interaction chain", "story-svg-title", "middle");
    const xs = [105, 180, 255, 330, 430, 505, 580, 655];
    xs.forEach((x, index) => {
      if (index < xs.length - 1 && index !== 3) {
        storyLine(svg, x + 13, 155, xs[index + 1] - 13, 155, index < 3 ? "story-source story-thick" : "story-solve story-thick");
      }
      storyShape(svg, "circle", { cx: x, cy: 155, r: 18, class: index < 4 ? "story-source-fill" : "story-solve-fill" });
      storyMathText(svg, x, 161, "d_" + index, "story-node-text", "middle", 34);
    });
    storyLine(svg, 354, 155, 405, 155, "story-error story-cut");
    storyText(svg, 380, 130, "cut", "story-svg-kicker story-error", "middle");
    storyShape(svg, "rect", { x: 78, y: 218, width: 280, height: 105, class: "story-note-box story-source-box" });
    storyShape(svg, "rect", { x: 402, y: 218, width: 280, height: 105, class: "story-note-box story-solve-box" });
    storyText(svg, 218, 252, "child eigensolve 1", "story-svg-label", "middle");
    storyText(svg, 542, 252, "child eigensolve 2", "story-svg-label", "middle");
    storyMathText(svg, 218, 289, "Q_1D_1Q_1^{§mathsf T}", "story-svg-symbol story-source", "middle", 190);
    storyMathText(svg, 542, 289, "Q_2D_2Q_2^{§mathsf T}", "story-svg-symbol story-solve", "middle", 190);
    storyLine(svg, 218, 323, 329, 352, "story-known story-rank-one story-draw", true);
    storyLine(svg, 542, 323, 431, 352, "story-known story-rank-one story-draw", true);
    storyShape(svg, "rect", { x: 330, y: 334, width: 100, height: 74, class: "story-note-box story-known-box" });
    storyText(svg, 380, 360, "MERGE", "story-svg-kicker story-known", "middle");
    storyMathText(svg, 380, 389, "§rho zz^{§mathsf T}", "story-svg-symbol story-known", "middle", 90);
    return;
  }

  storyLine(svg, 70, 235, 710, 235, "story-axis");
  storyLine(svg, 80, 390, 80, 55, "story-axis");
  const poles = [175, 310, 445, 580];
  poles.forEach((x, index) => {
    storyLine(svg, x, 65, x, 352, "story-known story-pole");
    storyMathText(svg, x, 378, "d_" + index, "story-svg-symbol story-known", "middle", 58);
  });
  [
    "M92 190 C122 185 148 135 166 65",
    "M181 400 C220 350 255 172 300 65",
    "M316 400 C355 350 390 172 435 65",
    "M451 400 C490 350 525 172 570 65",
    "M596 400 C620 342 650 205 704 176",
  ].forEach((d) => storyPath(svg, d, "story-law story-secular-curve story-draw"));
  [247, 382, 517, 642].forEach((x, index) => {
    storyShape(svg, "circle", { cx: x, cy: 235, r: 7, class: "story-solve-fill story-pulse", style: "animation-delay:" + index * 100 + "ms" });
    storyMathText(svg, x - 24, 211, "§lambda_" + index, "story-svg-symbol story-solve", "middle", 64);
  });
  storyMathText(svg, 650, 78, "f(§lambda)", "story-svg-title story-law", "middle", 110);
  storyMathText(svg, 390, 417, "§text{one root per gap; one exterior root for }§rho>0", "story-svg-caption", "middle", 420);
}

function renderStoryGraphic(algorithm, frame) {
  const svg = $("story-svg");
  if (!svg) return;
  if (algorithm === "cholesky") drawCholeskyStory(svg, frame);
  if (algorithm === "qr") drawQrStory(svg, frame);
  if (algorithm === "eigh") drawEighStory(svg, frame);
}

function renderStoryFrame(typeset = true) {
  if (typeset) window.MathJax?.typesetClear?.([document.querySelector(".story-player")]);
  const frames = STORIES[trace.algorithm];
  const frame = frames[storyFrame];
  $("story-label").textContent = frame.label;
  $("story-title").textContent = frame.title;
  $("story-copy").innerHTML = richMath(frame.copy);
  $("story-cue").innerHTML = richMath(frame.cue);
  $("story-counter").textContent = `${storyFrame + 1} / ${frames.length}`;
  const equationLines = frame.mathLines || [frame.math];
  $("story-equation").innerHTML = equationLines
    .map(
      (line) =>
        '<div class="story-equation-line">' +
        mathMarkup(line, escapeMarkup(storyMathFallback(line))) +
        "</div>",
    )
    .join("");
  $("story-prev").disabled = storyFrame === 0;
  const last = storyFrame === frames.length - 1;
  $("story-next").setAttribute("aria-label", last ? "Replay diagrams" : "Next diagram");
  $("story-next").innerHTML = last
    ? '<svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M3 4v6h6M3 10a9 9 0 1 1 2 8"/></svg>'
    : arrowIcon("right");
  $("story-prev").onclick = () => {
    storyFrame = Math.max(0, storyFrame - 1);
    renderStoryFrame();
  };
  $("story-next").onclick = () => {
    storyFrame = storyFrame === frames.length - 1 ? 0 : storyFrame + 1;
    renderStoryFrame();
  };
  $("story-dots").querySelectorAll("button").forEach((button) => {
    button.setAttribute("aria-pressed", String(Number(button.dataset.storyFrame) === storyFrame));
    button.onclick = () => {
      storyFrame = Number(button.dataset.storyFrame);
      renderStoryFrame();
    };
  });
  renderStoryGraphic(trace.algorithm, storyFrame);
  if (typeset) {
    const player = document.querySelector(".story-player");
    loadTypesetter().then(() => {
      if (!player.isConnected) return;
      queueStoryMathTypeset($("story-svg"));
      queueMathTypeset(player);
    });
  }
}

function chapterSpecialDiagram(type) {
  if (type === "qr-panel-strategies") {
    return (
      '<section class="chapter-special-diagram qr-strategy-compare" aria-label="Flat blocked and recursive Householder panel comparison">' +
        '<header><span>SAME PANEL · TWO SCHEDULES</span><div><h3>Blocking chooses the update boundary. Recursion chooses how the panel is built.</h3>' +
          '<p>Both finish with the same ordered Householder product; neither makes the right child independent of the left.</p></div></header>' +
        '<div class="qr-strategy-grid">' +
          '<article class="qr-strategy-card is-flat"><div class="strategy-question"><span>FLAT BLOCKED PANEL</span>' +
            '<strong>How many reflectors share one far update?</strong></div>' +
            '<div class="flat-reflector-chain" aria-label="serial reflector chain">' +
              '<i>H₀</i><b>→</b><i>H₁</i><b>→</b><i>···</i><b>→</b><i>H<sub>b−1</sub></i></div>' +
            '<div class="strategy-down-arrow">↓</div><div class="strategy-pack"><span>PACK</span><b>V, T for all b reflectors</b></div>' +
            '<div class="strategy-down-arrow">↓</div><div class="strategy-far-update"><span>ONE FAR APPLY</span>' +
              '<b>C ← C − V[Tᵀ(VᵀC)]</b></div>' +
            '<dl><div><dt>SERIAL DEPTH</dt><dd>b reflectors in one leaf</dd></div>' +
              '<div><dt>TRADEOFF</dt><dd>larger GEMMs, larger live panel state</dd></div></dl>' +
            '<footer><span>REAL n=352</span><b>128-column first leaf → external Gram / T / WY → 224-column terminal tail</b></footer>' +
          '</article>' +
          '<article class="qr-strategy-card is-recursive"><div class="strategy-question"><span>RECURSIVE PANEL</span>' +
            '<strong>How is that same b-column panel built from smaller leaves?</strong></div>' +
            '<ol class="recursive-panel-chain">' +
              '<li><span>1</span><div><b>Factor left leaf P₀</b><small>produce V₀, T₀</small></div></li>' +
              '<li><span>2</span><div><b>Apply Q₀ᵀ to right P₁</b><small>the causal edge remains</small></div></li>' +
              '<li><span>3</span><div><b>Factor transformed P₁</b><small>produce V₁, T₁</small></div></li>' +
              '<li class="is-merge"><span>4</span><div><b>Compose parent T₀₁</b><small>cross-child coupling becomes matrix work</small></div></li>' +
            '</ol>' +
            '<dl><div><dt>SERIAL DEPTH</dt><dd>left → near update → right</dd></div>' +
              '<div><dt>TRADEOFF</dt><dd>smaller leaf state, extra Gram / T assembly</dd></div></dl>' +
            '<footer><span>REAL n=1024</span><b>192 = 96 + 96 · parent T_apply assembled · one far apply</b></footer>' +
          '</article>' +
        '</div>' +
        '<div class="strategy-shared-invariant"><span>SAME ORTHOGONAL MAP</span>' +
          '<div>' + mathMarkup(
            "§begin{aligned}§law{Q_p}&=§law{Q_0Q_1}§§&=I-§solve{[V_0§;V_1]}§solve{T_{01}}§solve{[V_0§;V_1]}^{§mathsf T}§end{aligned}",
            "Qₚ = Q₀Q₁ = I − [V₀ V₁]T₀₁[V₀ V₁]ᵀ",
          ) + '</div><p>Blocked describes the representation and far-update boundary. Recursive describes the construction schedule inside it. Source stores T_apply=Tᵀ, so the off-diagonal block appears transposed.</p></div>' +
      '</section>'
    );
  }

  if (type === "eigh-certified-portfolio") {
    return (
      '<section class="chapter-special-diagram eigh-portfolio-diagram" aria-label="Source-backed n=512 eigensolver route tree">' +
        '<header><span>n=512 BATCH ROUTE · NOT TIMING</span><div><h3>Three device passes collapse a whole batch into one host-visible route decision.</h3>' +
          '<p>This is a retained shape-specific dispatcher, not a general mathematical classifier.</p></div></header>' +
        '<div class="portfolio-input"><span>INPUT DOMAIN</span><b>batch ≥ 128 · n = 512 · symmetric A</b></div><div class="portfolio-arrow">↓</div>' +
        '<ol class="portfolio-probe-pipeline" aria-label="Three source-backed probe launches">' +
          '<li><span>01 · ROW STATS</span><b>eᵢ, dᵢ, sᵢ</b><small>16 rows per Triton program</small></li>' +
          '<li><span>02 · MATRIX REDUCE</span><b>trace, F², min/max eᵢ, max sᵢ</b><small>one program per matrix</small></li>' +
          '<li><span>03 · ROUTE FLAGS</span><b>heuristic bitmask φ</b><small>one program reduces the batch</small></li>' +
        '</ol>' +
        '<div class="portfolio-host-gate"><span>HOST-VISIBLE DECISION</span><b>flags.item()</b><p>Synchronize one scalar; Python evaluates an ordered dispatch.</p></div>' +
        '<section class="portfolio-fanout"><header><span>ORDERED BIT TESTS</span><b>left → right · first returning route wins · clustered attempt may decline</b></header>' +
          '<div class="portfolio-routes">' +
            '<article class="is-exact"><span>01 · bit 0</span><b>Four-probe zero-offdiagonal shortcut</b></article>' +
            '<article class="is-dense"><span>02 · bit 2</span><b>Dense profile</b></article>' +
            '<article class="is-rank"><span>03 · bit 3</span><b>Rank-deficient path</b></article>' +
            '<article class="is-cluster"><span>04 · bits 5+6 · bit 1 clear</span><b>Clustered attempt · may decline</b></article>' +
            '<article class="is-floor"><span>05 · otherwise</span><b>General eigensolver</b></article>' +
          '</div>' +
        '</section><div class="portfolio-arrow is-captioned"><span>route-specific safety</span>↓</div>' +
        '<div class="portfolio-safety">' +
          '<div><span>ADMISSION GUARD</span><b>Source-specific profile, never a structure proof</b></div>' +
          '<div><span>RISK → REPAIR</span><b>Some specialist paths check or replace risky matrices</b></div>' +
          '<div><span>EXTERNAL AUTHORITY</span><b>Public checker judges every return</b></div>' +
        '</div>' +
        '<div class="portfolio-contract"><span>ONE PUBLIC CONTRACT</span>' +
          '<div>' + mathMarkup(
            "§begin{aligned}§source A§solve Q&=§solve Q§law §Lambda,§qquad §law{Q^{§mathsf T}Q}=I§§§error r&§le§varepsilon_r,§qquad §error o§le§varepsilon_q§end{aligned}",
            "AQ = QΛ, QᵀQ = I; residual and orthogonality pass",
          ) + '</div>' +
          '<a href="../eigh/reports/E3631_R1_E3629_HYBRID_20260717.md">PROVENANCE · PRODUCTION ROUTE AUDIT ↗</a></div>' +
      '</section>'
    );
  }

  return "";
}

function renderLeaderboardCard() {
  const leaderboard = ROUTES[trace.algorithm].leaderboard;
  $("leaderboard-link").href = leaderboard.url;
  $("leaderboard-link").title =
    `GPU MODE problem ${leaderboard.problemId} ${leaderboard.challenge} B200 ranking, verified ${leaderboard.verified}`;
  $("leaderboard-link").setAttribute(
    "aria-label",
    `#${leaderboard.rank} on GPU MODE. ${leaderboard.challenge}, B200, ${leaderboard.scoreMs.toFixed(6)} milliseconds, for ${leaderboard.account}`,
  );
  $("leaderboard-rank").textContent = `#${leaderboard.rank}`;
}

// Render the grids near the reader, keeping the explanation and the
// formula list available to search and to assistive tools from the start.
function renderExample(element, index) {
  const { algorithm, chapter } = element.dataset;
  const annotation = MATRIX_STEP_MAPS[algorithm][chapter][index];
  window.MathJax?.typesetClear?.([element]);
  element.innerHTML = matrixMapMarkup(algorithm, annotation, Number(chapter), index);
  if (window.MathJax?.startup?.promise) queueMathTypeset(element);
}

const gridObserver = new IntersectionObserver((entries, observer) => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting || !target.isConnected) continue;
    observer.unobserve(target);
    if (!target.hasChildNodes()) renderExample(target, 0);
  }
}, { rootMargin: "0px 0px 650px" });

function chapterMarkup(algorithm, chapter, chapterIndex) {
  const { title, lead, body, derivation, flow, specialDiagram } = chapter;
  const id = `lesson-${algorithm}-${chapterIndex + 1}`;
  const steps = derivation.map(([equation, note], index) => `
    <li>
      <button class="step-choice" type="button" aria-pressed="${index === 0}" aria-controls="${id}-example">
        <span class="step-number">${index + 1}</span>
        <span class="step-formula">${mathMarkup(TUTORIAL_MATH[algorithm][chapterIndex][index], equation)}</span>
        <span class="step-note">${richMath(note)}</span>
      </button>
    </li>
  `).join("");
  const operations = flow ? `
    <div class="concept-flow" aria-label="Operation sequence">
      ${flow.map(([label, name, detail]) => `
        <div><span>${label}</span><strong>${richMath(name)}</strong><p>${richMath(detail)}</p></div>
      `).join("")}
    </div>` : "";
  return `
    <section class="lesson" id="${id}">
      <header class="lesson-header">
        <p class="section-label">Chapter ${String(chapterIndex + 1).padStart(2, "0")}</p>
        <h2>${title}</h2>
        <p class="lesson-lead">${richMath(lead)}</p>
      </header>
      <details class="explanation">
        <summary>Why it works</summary>
        ${body.map((paragraph) => `<p>${richMath(paragraph)}</p>`).join("")}
      </details>
      ${specialDiagram ? `<details class="explanation">
        <summary>${algorithm === "qr" ? "Compare panel schedules" : "Trace the n = 512 decision tree"}</summary>
        ${chapterSpecialDiagram(specialDiagram)}</details>` : ""}
      <section class="derivation" aria-label="Step-by-step derivation">
        <header>
          <h3>${chapter.derivationLabel || "Worked example"}</h3>
          <span class="step-tip">Select a step to update the example</span>
          <div class="step-controls">
            <button type="button" aria-label="Previous step" disabled>${arrowIcon("left")}</button>
            <span aria-live="polite">1 / ${derivation.length}</span>
            <button type="button" aria-label="Next step">${arrowIcon("right")}</button>
          </div>
        </header>
        <div class="step-layout">
          <ol>${steps}</ol>
          <aside id="${id}-example" aria-live="polite" data-chapter="${chapterIndex}" data-algorithm="${algorithm}"></aside>
        </div>
      </section>
      ${operations}
      <aside class="chapter-result">
        <strong>${richMath(chapter.resultTitle)}</strong>
        <p>${richMath(chapter.result)}</p>
      </aside>
    </section>`;
}

function initializeExamples() {
  gridObserver.disconnect();
  document.querySelectorAll(".derivation").forEach((section) => {
    const steps = [...section.querySelectorAll(".step-choice")];
    const example = section.querySelector("aside");
    gridObserver.observe(example);
    const [prev, next] = section.querySelectorAll(".step-controls button");
    let active = 0;
    function show(index) {
      if (index === active) return;
      steps[active].setAttribute("aria-pressed", "false");
      active = index;
      steps[index].setAttribute("aria-pressed", "true");
      renderExample(example, index);
      prev.disabled = index === 0;
      next.disabled = index === steps.length - 1;
      section.querySelector(".step-controls span").textContent = `${index + 1} / ${steps.length}`;
      fitDisplayedMath(section);
    }
    prev.onclick = () => show(active - 1);
    next.onclick = () => show(active + 1);
    steps.forEach((step, index) => {
      step.onclick = () => show(index);
    });
  });
}

function arrowIcon(direction) {
  const path = direction === "left" ? "M20 12H4m7-7-7 7 7 7" : "M4 12h16m-7-7 7 7-7 7";
  return `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg>`;
}

function renderTutorial(algorithm, tutorial) {
  $("tutorial-toc").innerHTML = `
    <a href="#visual-story" aria-current="location">Visual intuition</a>
    ${tutorial.chapters.map((chapter, i) => `
      <a href="#lesson-${algorithm}-${i + 1}">
        <span>${String(i + 1).padStart(2, "0")}</span>${chapter.short}
      </a>`).join("")}
    <a href="#kernel-focus">Kernel explorer</a>
    <a href="#evidence">Benchmarks</a>`;

  const notation = tutorial.notation.map(([symbol, meaning], index) => {
    const [texSource, role] = NOTATION_MATH[algorithm][index];
    return `<div class="notation-${role}">
      <dt>${mathMarkup(texSource, symbol, true)}</dt><dd>${richMath(meaning)}</dd>
    </div>`;
  }).join("");
  $("tutorial").innerHTML = `
    <section id="visual-story" class="visual-story" aria-label="Visual intuition">
      <header class="story-header">
        <h2>Visual intuition</h2>
        <div class="story-controls">
          <div id="story-dots" aria-label="Visual steps">
            ${STORIES[algorithm].map((frame, index) => `
              <button type="button" data-story-frame="${index}" aria-label="Step ${index + 1}. ${frame.title}"></button>
            `).join("")}
          </div>
          <span id="story-counter"></span>
          <button id="story-prev" type="button" aria-label="Previous diagram">${arrowIcon("left")}</button>
          <button id="story-next" type="button" aria-label="Next diagram">${arrowIcon("right")}</button>
        </div>
      </header>
      <div class="story-player">
        <div class="story-narrative" aria-live="polite">
          <span class="section-label" id="story-label"></span>
          <h3 id="story-title"></h3>
          <p id="story-copy"></p>
          <div id="story-equation" class="story-equation"></div>
          <p id="story-cue"></p>
        </div>
        <div class="story-canvas">
          <svg id="story-svg" viewBox="0 0 760 430" role="img" aria-labelledby="story-title" aria-describedby="story-copy"></svg>
        </div>
      </div>
      <details class="overview">
        <summary>${tutorial.question}</summary>
        <ol class="problem-spine">
          ${tutorial.framing.map((stage, index) => `
            <li><span class="step-number">${index + 1}</span>
              <div><h3>${stage.title}</h3><p>${richMath(stage.detail)}</p></div>
              <div class="problem-spine-equation">${mathMarkup(stage.math, escapeMarkup(storyMathFallback(stage.math)))}</div>
            </li>`).join("")}
        </ol>
      </details>
      <details class="notation-guide">
        <summary>Notation and correctness checks</summary>
        <ul>${tutorial.invariants.map((item) => `<li>${richMath(item)}</li>`).join("")}</ul>
        <dl>${notation}</dl>
      </details>
    </section>
    ${tutorial.chapters.map((chapter, index) => chapterMarkup(algorithm, chapter, index)).join("")}
    ${selectedKernelCasesMarkup(algorithm)}`;

  storyFrame = 0;
  renderStoryFrame(false);
  initializeExamples();
  initializeKernelMicroscope(algorithm);
  document.querySelectorAll(".tutorial-content details").forEach((element) => {
    element.ontoggle = () => { if (element.open) fitDisplayedMath(element); };
  });
  $("model-title").textContent = algorithm === "eigh" ? "Eigensolver phases" : "Dependency simulator";
  $("model-intro").textContent = algorithm === "eigh"
    ? "Follow a dense symmetric matrix through the three stages of a classical eigensolver."
    : "Replay the blocked algorithm, then enable lookahead to see which tasks overlap. Time is measured in model units. A production kernel can combine several tasks.";
  if (location.hash) requestAnimationFrame(updateReadingPosition);
}

function renderImplementation() {
  if (window.MathJax?.typesetClear) {
    window.MathJax.typesetClear([document.querySelector("main")]);
  }
  const route = ROUTES[trace.algorithm];
  const tutorial = TUTORIALS[trace.algorithm];
  const links = route.links
    .map(([label, href]) => `<a href="${href}">${label}</a>`)
    .join("");

  renderLeaderboardCard();

  renderTutorial(trace.algorithm, tutorial);

  $("route-algorithm").textContent = trace.algorithm.toUpperCase();
  $("artifact-size").textContent = route.artifactSize;
  $("implementation").innerHTML = `
    <div class="route-explanation">
      <p class="route-summary">${richMath(route.summary)}</p>
      <p class="route-caveat"><strong>In production</strong> ${richMath(route.caveat)}</p>
    </div>
    <ol class="route-stages">
      ${route.pipeline
        .map(
          (step) => `
            <li style="--step-color:${step.color}">
              <span>${step.label}</span>
              <div><strong>${richMath(step.title)}</strong><p>${richMath(step.detail)}</p></div>
            </li>
          `,
        )
        .join("")}
    </ol>
    <div class="route-meta">
      <span><small>${route.artifactBoundary}</small><code>sha256 ${route.hash.slice(0, 12)}…</code></span>
      <nav>${links}</nav>
    </div>
  `;
  document.title = `${trace.algorithm.toUpperCase()} tutorial · Linalg GPU`;
  watchMathSections();
}

function renderMatrix() {
  const svg = $("matrix");
  clear(svg);
  const tileCount = trace.tile_count;
  const cell = Math.min(58, 270 / tileCount);
  const x0 = 46;
  const y0 = 38;
  const doneAt = cutoff();

  for (let row = 0; row < tileCount; row += 1) {
    for (let column = 0; column < tileCount; column += 1) {
      let color = "var(--line)";
      for (const item of trace.events) {
        if (
          item.end_us <= doneAt &&
          item.tiles.some(([r, c]) => r === row && c === column)
        ) {
          color = kernelColor(item.kernel);
        }
      }
      svg.append(
        svgElement("rect", {
          x: x0 + column * cell,
          y: y0 + row * cell,
          width: cell - 2,
          height: cell - 2,
          rx: 1,
          fill: color,
        }),
      );
    }
  }

  for (let index = 0; index < tileCount; index += 1) {
    svg.append(
      svgElement(
        "text",
        {
          x: x0 + index * cell + cell / 2,
          y: y0 - 10,
          class: "axis-label",
          "text-anchor": "middle",
        },
        String(index),
      ),
    );
    svg.append(
      svgElement(
        "text",
        {
          x: x0 - 13,
          y: y0 + index * cell + cell / 2 + 4,
          class: "axis-label",
          "text-anchor": "middle",
        },
        String(index),
      ),
    );
  }

  const kernels = unique(trace.events.map((item) => item.kernel));
  $("legend").innerHTML = kernels
    .map(
      (kernel) =>
        `<span class="swatch"><i style="background:${kernelColor(kernel)}"></i>${kernel}</span>`,
    )
    .join("");
}

function renderDag() {
  const svg = $("dag");
  clear(svg);
  const doneAt = cutoff();
  const columns = new Map();

  for (const item of trace.events) {
    const level = Math.max(
      0,
      ...item.depends_on.map((id) => (columns.get(id) ?? -1) + 1),
    );
    columns.set(item.id, level);
  }

  const maxLevel = Math.max(1, ...columns.values());
  const groups = {};
  for (const item of trace.events) {
    const level = columns.get(item.id);
    (groups[level] ??= []).push(item);
  }

  const positions = {};
  const horizontalStep = Math.max(74, 780 / maxLevel);
  const rows = Math.max(...Object.values(groups).map((items) => items.length));
  const height = Math.max(125, (rows - 1) * 36);
  const width = horizontalStep * maxLevel + 120;
  svg.setAttribute("viewBox", `0 0 ${width} ${height + 80}`);
  svg.style.minWidth = `${width * .85}px`;
  for (const [level, items] of Object.entries(groups)) {
    items.forEach((item, index) => {
      positions[item.id] = {
        x: 55 + Number(level) * horizontalStep,
        y: 40 + (items.length === 1 ? height / 2 : index * height / (items.length - 1)),
      };
    });
  }

  for (const item of trace.events) {
    for (const dependency of item.depends_on) {
      const from = positions[dependency];
      const to = positions[item.id];
      if (!from || !to) continue;
      svg.append(
        svgElement("path", {
          d: `M${from.x + 42},${from.y} C${from.x + 72},${from.y} ${to.x - 30},${to.y} ${to.x - 8},${to.y}`,
          class: "edge",
        }),
      );
    }
  }

  for (const item of trace.events) {
    const position = positions[item.id];
    const active = item.end_us <= doneAt;
    svg.append(
      svgElement("rect", {
        x: position.x - 8,
        y: position.y - 13,
        width: 53,
        height: 26,
        rx: 2,
        fill: kernelColor(item.kernel),
        class: `task ${active ? "" : "inactive"}`,
      }),
    );
    svg.append(
      svgElement(
        "text",
        {
          x: position.x + 18,
          y: position.y + 4,
          class: "node-label",
          "text-anchor": "middle",
        },
        item.kernel,
      ),
    );
  }
}

function renderGantt() {
  const svg = $("gantt");
  clear(svg);
  const total = maxTime();
  const doneAt = cutoff();
  const streams = unique(trace.events.map((item) => item.stream));
  const unit = " units";
  const x0 = 105;
  const width = 745;
  const height = Math.max(180, 70 + streams.length * 56);
  svg.setAttribute("viewBox", `0 0 900 ${height}`);

  streams.forEach((stream, index) => {
    const y = 37 + index * 56;
    svg.append(
      svgElement("text", { x: 8, y: y + 18, class: "stream-label" }, stream),
    );
    svg.append(
      svgElement("line", {
        x1: x0,
        y1: y + 27,
        x2: x0 + width,
        y2: y + 27,
        stroke: "var(--line)",
      }),
    );

    for (const item of trace.events.filter((entry) => entry.stream === stream)) {
      const x = x0 + (width * item.start_us) / total;
      const barWidth = Math.max(
        2,
        (width * (item.end_us - item.start_us)) / total,
      );
      svg.append(
        svgElement("rect", {
          x,
          y,
          width: barWidth,
          height: 24,
          rx: 1,
          fill: kernelColor(item.kernel),
          class: item.end_us <= doneAt ? "" : "inactive",
        }),
      );
      if (barWidth >= 34) {
        svg.append(
          svgElement(
            "text",
            { x: x + 3, y: y + 16, class: "node-label" },
            item.kernel,
          ),
        );
      }
    }
  });

  for (let tick = 0; tick <= 4; tick += 1) {
    const x = x0 + (width * tick) / 4;
    svg.append(
      svgElement("line", {
        x1: x,
        y1: 20,
        x2: x,
        y2: 30,
        stroke: "var(--faint)",
      }),
    );
    svg.append(
      svgElement(
        "text",
        { x, y: 16, class: "axis-label", "text-anchor": "middle" },
        `${Math.round((total * tick) / 4)}${unit}`,
      ),
    );
  }

  $("gantt-title").textContent = "Model schedule";
  $("gantt-caption").textContent =
    "Compare idle gaps with lookahead on and off.";
}

function renderEigh() {
  const phases = [
    {
      name: "Reduction · A → T",
      detail: "Householder / compact-WY",
      behavior:
        "Orthogonal transformations reduce A to tridiagonal T. Grouping them moves more work into matrix multiplication.",
      color: "#192133",
    },
    {
      name: "Structured solve · T → S",
      detail: "divide-and-conquer / secular roots",
      behavior:
        "The tridiagonal problem has its own dependency structure; divide-and-conquer exposes independent leaves and merge levels.",
      color: "#344360",
    },
    {
      name: "Back-transform · Q = QₕS",
      detail: "reflector replay + certificate",
      behavior:
        "Apply accumulated orthogonal transforms to S, then check spectral residual, ordering, and orthogonality.",
      color: "#2443b7",
    },
  ];

  const stack = phases
    .map(
      (phase) =>
        `<div style="width:33.333%;background:${phase.color}"><strong>${phase.name}</strong><small>${phase.detail}</small></div>`,
    )
    .join("");
  const notes = phases
    .map(
      (phase) =>
        `<li><strong>${phase.name}</strong><span>${phase.behavior}</span></li>`,
    )
    .join("");

  $("phases").innerHTML = `
    <div class="phase-stack">${stack}</div>
    <ol class="phase-list">${notes}</ol>
    <p class="note">CONCEPTUAL BASELINE — equal widths show order only. Production may dispatch a certified specialist that bypasses this literal path while preserving the same output contract.</p>
  `;
}

function renderModelNote() {
  if (trace.algorithm === "eigh") {
    $("model-note").textContent =
      "CONCEPTUAL BASELINE / A → T → S → Q / PHASE WIDTHS DO NOT REPRESENT TIME";
    return;
  }
  const mode = $("lookahead").checked ? "LOOKAHEAD" : "SERIALIZED";
  $("model-note").textContent =
    `${trace.algorithm.toUpperCase()} / ${trace.tile_count}×${trace.tile_count} TILES / ` +
    `${mode} / MAKESPAN ${Math.round(maxTime())} MODEL UNITS`;
}

function renderTakeaway() {
  if (trace.algorithm === "qr") {
    $("takeaway-title").textContent = "QR: a longer panel dependency chain";
    $("takeaway").textContent =
      "GEQRT and TSQRT serialize the panel. LARFB and SSRFB expose a wide update frontier but must wait for reflectors. Lookahead overlaps the next panel with trailing work that is still running.";
  } else if (trace.algorithm === "cholesky") {
    $("takeaway-title").textContent = "Cholesky: a short critical path and wide trailing updates";
    $("takeaway").textContent =
      "POTRF and TRSM open one tile column, then SYRK and GEMM spread across the trailing submatrix. With lookahead, the panel lane overlaps update lanes and changes both idle gaps and model makespan.";
  } else {
    $("takeaway-title").textContent = "Three phases of the symmetric eigensolver";
    $("takeaway").textContent =
      "The middle step solves a narrow tridiagonal system. Most of the dense matrix work happens during reduction and back-transformation.";
  }
}

function highlightBenchmark() {
  document.querySelectorAll(".benchmark-suite").forEach((element) => {
    element.classList.toggle(
      "selected",
      element.dataset.algorithm === trace.algorithm,
    );
  });
}

function render() {
  if (renderedAlgorithm !== trace.algorithm) {
    renderImplementation();
    renderedAlgorithm = trace.algorithm;
    highlightBenchmark();
  }
  if (!$("model-lab").open) return;
  renderModelNote();
  renderTakeaway();

  const isEigh = trace.algorithm === "eigh";
  const hasEvents = trace.events.length > 0;
  const hasTiles = trace.events.some((item) => item.tiles.length > 0);

  $("matrix-card").classList.toggle("hidden", isEigh || !hasTiles);
  $("dag-card").classList.toggle("hidden", isEigh || !hasEvents);
  $("gantt-card").classList.toggle("hidden", !hasEvents);
  $("eigh-card").classList.toggle("hidden", !isEigh);
  $("dependency-controls").classList.toggle("hidden", isEigh);
  $("lookahead").disabled = isEigh;
  $("scrubber").disabled = !hasEvents;
  $("play").disabled = !hasEvents;

  if (isEigh) renderEigh();
  if (hasTiles && !isEigh) renderMatrix();
  if (hasEvents && !isEigh) renderDag();
  if (hasEvents) renderGantt();

  $("time-value").textContent = hasEvents
    ? `${Math.round(cutoff())} / ${Math.round(maxTime())} units`
    : "phase view";
}

$("model-lab").ontoggle = () => {
  if ($("model-lab").open) render();
  else clearInterval(timer);
};

function rebuildModel() {
  clearInterval(timer);
  trace = makeModelTrace();
  $("scrubber").value = 1;
  render();
}

function chooseAlgorithm(algorithm) {
  if (renderedAlgorithm === algorithm) return;
  rebuildModel();
}

function updateReadingPosition() {
  const toc = [...$("tutorial-toc").children];
  const active = toc.filter((link) => $(link.hash.slice(1)).getBoundingClientRect().top <= 155).pop() || toc[0];
  const primary = ["#kernel-focus", "#evidence"].includes(active.hash) ? active.hash : "#visual-story";
  for (const link of [...toc, ...$("primary").children]) {
    if (link === active || (link.parentElement === $("primary") && link.hash === primary)) {
      if (!link.hasAttribute("aria-current")) link.setAttribute("aria-current", "location");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  const label = $("contents-toggle").querySelector("span");
  const title = active === toc[0] ? "On this page" : active.lastChild.textContent.trim();
  if (label.textContent !== title) label.textContent = title;
}
let scrollFrame;
window.addEventListener("scroll", () => {
  if (scrollFrame) return;
  scrollFrame = requestAnimationFrame(() => {
    updateReadingPosition();
    scrollFrame = null;
  });
}, { passive: true });

$("tiles").oninput = () => {
  $("tile-value").textContent = `${$("tiles").value}×${$("tiles").value}`;
  rebuildModel();
};
$("lookahead").onchange = rebuildModel;
$("scrubber").oninput = render;
$("play").onclick = () => {
  clearInterval(timer);
  $("scrubber").value = 0;
  timer = setInterval(() => {
    const next = Number($("scrubber").value) + 0.02;
    if (next >= 1) {
      $("scrubber").value = 1;
      clearInterval(timer);
    } else {
      $("scrubber").value = next;
    }
    render();
  }, 45);
};
function geometricMean(values) {
  return Math.exp(
    values.reduce((sum, value) => sum + Math.log(value), 0) / values.length,
  );
}

function benchmarkLabel(algorithm, row) {
  if (algorithm === "qr") {
    return `b${row.batch} · n${row.n} · ${row.profile}`;
  }
  if (algorithm === "eigh") {
    return `b${row.batch} · n${row.n} · ${row.case}`;
  }
  return `#${String(row.index).padStart(2, "0")} · b${row.batch} · n${row.n} · c${row.cond} · s${row.seed}`;
}

function applyOnlineSnapshot(snapshot) {
  Object.entries(snapshot.leaderboards).forEach(([algorithm, online]) => {
    if (!ROUTES[algorithm]) return;
    Object.assign(ROUTES[algorithm].leaderboard, {
      rank: online.rank,
      problemId: online.problem_id,
      challenge: online.display_name,
      account: online.account,
      scoreMs: online.score_ms,
      submissionId: online.submission_id,
      lineCount: online.line_count,
      benchmarkCount: online.benchmark_count,
      verified: snapshot.verified_on,
      url: online.leaderboard_url,
    });
  });
}

async function renderBenchmarks() {
  const target = $("benchmarks");
  const suites = [
    ["qr", "qr-public.json", false],
    ["eigh", "eigh-public.json", false],
    ["cholesky", "cholesky-public-local.json", true],
  ];
  try {
    const loadJson = async (path) => {
      const response = await fetch(path);
      if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
      return response.json();
    };
    const [snapshot, ...loaded] = await Promise.all([
      loadJson("../results/gb200/gpumode-online-snapshot.json"),
      ...suites.map(async ([algorithm, filename, local]) => (
        [algorithm, await loadJson(`../results/gb200/${filename}`), local, filename]
      )),
    ]);
    applyOnlineSnapshot(snapshot);
    renderLeaderboardCard();
    target.innerHTML = loaded
      .map(([algorithm, rows, local, filename]) => {
        const max = Math.max(...rows.map((row) => row.mean_ms));
        const passed = rows.filter(
          (row) => row.status === "pass" && row.correctness === true,
        ).length;
        const geomean = geometricMean(rows.map((row) => row.mean_ms));
        const bars = rows
          .map(
            (row) => `
              <div class="bench-row">
                <span>${benchmarkLabel(algorithm, row)}</span>
                <span class="bar-track"><i style="width:${Math.max(1, (100 * row.mean_ms) / max)}%"></i></span>
                <b>${row.mean_ms.toFixed(4)} ms</b>
              </div>
            `,
          )
          .join("");
        const boundary = local
          ? '<span class="evidence-tag local">local-compatible</span>'
          : '<span class="evidence-tag">evaluator-compatible</span>';
        const online = snapshot.leaderboards[algorithm];
        const measurementLabel = local
          ? "GB200 · Post-competition build"
          : "GB200 · Repository build";
        const scoreLabel = "ms · geometric mean of case times";
        const alignmentNote = algorithm === "cholesky"
          ? `Cases #00–#14 follow the official order. The local build includes changes made after the contest. GPU MODE publishes no source hash for verifying an exact match.`
          : `The leaderboard records competition submission ${online.submission_id}. The chart below measures a separate repository build.`;
        const postCompetition = ROUTES[algorithm].postCompetition;
        const postCompetitionCard = postCompetition
          ? `
            <section class="post-competition-card" aria-label="Post-competition Cholesky optimization">
              <header>
                <span>POST-COMPETITION SUCCESSOR</span>
                <strong>Faster updates for large matrices</strong>
              </header>
              <p>After the contest, large-shape routes were reworked using implementation ideas studied from other contestants' solutions, together with retained schedules and generated CUDA.</p>
              <dl>
                ${postCompetition.routes.map((route) => `
                  <div>
                    <dt>${route.size} CONTROLLED A/B</dt>
                    <dd>−${route.speedupPct.toFixed(2)}%<br><small>${route.beforeUs.toFixed(3)} → ${route.afterUs.toFixed(3)} µs</small></dd>
                  </div>
                `).join("")}
                <div>
                  <dt>LOCAL BEST GEOMEAN</dt>
                  <dd>${postCompetition.localBestMs.toFixed(6)} ms<br><small>best across the retained 15 rows</small></dd>
                </div>
              </dl>
              <p class="post-competition-boundary">The A/B tests measure the two changes above. The local best uses a different harness and statistic, so it cannot replace the ${online.score_ms.toFixed(6)} ms leaderboard score.</p>
            </section>
          `
          : "";
        return `
          <section class="benchmark-suite" data-algorithm="${algorithm}">
            <section class="competition-snapshot" aria-label="Original GPU MODE result">
              <header>
                <div><span>GPU MODE · ${snapshot.verified_on}</span><strong>${online.display_name} · ${online.account}</strong></div>
                <a href="${online.leaderboard_url}" target="_blank" rel="noreferrer">View ranking ↗</a>
              </header>
              <dl>
                <div><dt>PLACEMENT</dt><dd>#${online.rank}</dd></div>
                <div><dt>ONLINE SCORE</dt><dd>${online.score_ms.toFixed(6)} ms</dd></div>
                <div><dt>SUBMISSION</dt><dd>${online.submission_id}</dd></div>
                <div><dt>OFFICIAL CASES</dt><dd>${online.benchmark_count}</dd></div>
              </dl>
              <p>${alignmentNote}</p>
            </section>
            <div class="retained-measurement-head">
              <div><span>${measurementLabel}</span><small>sha256 ${ROUTES[algorithm].hash.slice(0, 12)}…</small></div>
              ${boundary}
            </div>
            <div class="suite-score">
              <strong>${geomean.toFixed(4)}</strong>
              <span>${scoreLabel}</span>
            </div>
            <p class="suite-pass">${passed} of ${rows.length} cases passed correctness checks.</p>
            <div class="bench-list">
              <header><span>${local ? "Case · batch · size · condition · seed" : "Batch · size · profile"}</span><span>Mean time</span></header>
              ${bars}
            </div>
            <a class="raw-data" href="../results/gb200/${filename}">View raw measurements ↗</a>
            ${postCompetitionCard || `<p class="credit">${ROUTES[algorithm].summary}</p>`}
          </section>
        `;
      })
      .join("");
    highlightBenchmark();
  } catch (error) {
    target.innerHTML = `
      <p class="note">Cannot load measured results: ${error.message}. Serve or publish the complete repository root, not the <code>demo/</code> directory alone.</p>
    `;
  }
}

validateTutorialSchemas();
chooseAlgorithm(algorithmFromLocation());
window.addEventListener("algorithmchange", () => chooseAlgorithm(algorithmFromLocation()));
// Bookmarked fragments can precede the dynamic chapter markup.
if (location.hash && location.hash !== "#top") {
  $(location.hash.slice(1))?.scrollIntoView();
}
const benchmarkObserver = new IntersectionObserver(([entry], observer) => {
  if (!entry.isIntersecting) return;
  observer.disconnect();
  renderBenchmarks();
}, { rootMargin: "900px 0px" });
benchmarkObserver.observe($("evidence"));

let mathFitFrame = 0;
window.addEventListener("resize", () => {
  cancelAnimationFrame(mathFitFrame);
  mathFitFrame = requestAnimationFrame(() => fitDisplayedMath(document.querySelector("main")));
});
