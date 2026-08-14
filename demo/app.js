const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

const COLORS = {
  POTRF: "#c1ca65",
  TRSM: "#dea757",
  SYRK: "#72a89a",
  GEMM: "#7ea3bf",
  GEQRT: "#a99dcc",
  TSQRT: "#c98c62",
  LARFB: "#78a99a",
  SSRFB: "#8ba5c0",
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
        color: "#7ea3bf",
      },
      {
        label: "02",
        title: "Small-matrix leaves",
        detail: "Persistent register/shared-memory paths remove launch and indexing overhead.",
        color: "#a99dcc",
      },
      {
        label: "03",
        title: "Causal panels",
        detail: "Large routes compress prior panels and use guarded mixed-precision updates.",
        color: "#72a89a",
      },
      {
        label: "04",
        title: "Contract gates",
        detail: "Reconstruction, triangular structure, finiteness, and positive diagonal remain authoritative.",
        color: "#c1ca65",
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
        color: "#7ea3bf",
      },
      {
        label: "02",
        title: "Householder panel",
        detail: "Reflectors are generated on the serial panel dependency chain.",
        color: "#a99dcc",
      },
      {
        label: "03",
        title: "Compact-WY update",
        detail: "Grouped reflectors turn the wide trailing update into Tensor-Core-shaped work.",
        color: "#dea757",
      },
      {
        label: "04",
        title: "Compact output",
        detail: "Write H and τ; reconstruct Q only for correctness or downstream use.",
        color: "#c1ca65",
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
        color: "#7ea3bf",
      },
      {
        label: "02",
        title: "General eigensolver path",
        detail: "Inputs outside a retained shortcut's guard use the general reduction–solve–back-transform route.",
        color: "#a99dcc",
      },
      {
        label: "03",
        title: "Guarded shortcuts",
        detail: "Shape- and profile-specific branches remove work only in their admitted input domain.",
        color: "#72a89a",
      },
      {
        label: "04",
        title: "Route-specific safety",
        detail: "Some specialist paths repair or replace risky matrices; the public checker remains authoritative.",
        color: "#c1ca65",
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
    progress: "CHOLESKY · THE DEPENDENCY PROBLEM",
    title: "One serial pivot unlocks a matrix-wide update.",
    subtitle:
      "The hard part is dependency, not FLOPs: pivot j must wait for columns 0,…,j−1. The scientific question is how to keep that exact recurrence while turning the remaining cubic work into wide matrix multiplication.",
    question:
      "The pivot is serial. What becomes independent the instant it is known?",
    framing: [
      {
        label: "01 · MATHEMATICAL TRUTH",
        title: "The next pivot depends on every old column",
        detail: "Old directions have already explained part of aⱼⱼ. The new diagonal is the positive residual length, so pivot j cannot jump over its history.",
        math: "§ell_{jj}=§sqrt{a_{jj}-§sum_{k§lt j}§ell_{jk}^{2}}",
      },
      {
        label: "02 · ALGEBRAIC ESCAPE",
        title: "A Schur complement isolates everything still unexplained",
        detail: "Blocking changes no mathematics. It packages the completed block column into one exact rank-b subtraction on the trailing matrix.",
        math: "S=A_{11}-L_{10}L_{10}^{§mathsf T}",
      },
      {
        label: "03 · PARALLEL FORM",
        title: "A narrow causal spine feeds a two-dimensional update",
        detail: "POTRF and the panel solve remain ordered. Once the panel exists, independent SYRK/GEMM output tiles carry almost all O(n³) work.",
        math: "§text{pivot}§to§text{panel}§to§{S_{ij}§}_{i§ge j}",
      },
    ],
    storyTitle: "Watch one pivot create the parallel work",
    storyIntro:
      "Follow one concrete invariant from residual energy to a positive pivot, then watch that single scalar decision open an entire column and trailing matrix.",
    equation: "A = LL<sup>T</sup>",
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
        kicker: "01 · START FROM THE PRODUCT",
        title: "Every entry of L follows from one triangular sum",
        lead:
          "Do not begin with POTRF or Tensor Cores. Begin by multiplying a lower-triangular matrix by its transpose and isolate the one unknown that can be solved next.",
        body: [
          "Because L is lower triangular, row i contains nonzeros only through column i. In the product LLᵀ, entry (i,j) therefore receives contributions only from columns k ≤ min(i,j). This is the source of the algorithm’s left-to-right causality.",
          "Assume columns 0,…,j−1 are already known. For the diagonal entry (j,j), every term except lⱼⱼ is known. Positive definiteness makes the remaining radicand positive. Once lⱼⱼ is available, all entries below it can be obtained by division.",
        ],
        derivation: [
          [
            "a<sub>ij</sub> = (LL<sup>T</sup>)<sub>ij</sub> = ∑<sub>k=0</sub><sup>min(i,j)</sup> l<sub>ik</sub>l<sub>jk</sub>",
            "Expand the matrix product and use triangularity to truncate the sum.",
          ],
          [
            "a<sub>jj</sub> = ∑<sub>k&lt;j</sub> l<sub>jk</sub><sup>2</sup> + l<sub>jj</sub><sup>2</sup>",
            "At a diagonal position, split the known history k&lt;j from the new pivot term.",
          ],
          [
            "l<sub>jj</sub> = √(a<sub>jj</sub> − ∑<sub>k&lt;j</sub> l<sub>jk</sub><sup>2</sup>)",
            "Choose the positive root; this convention makes the Cholesky factor unique.",
          ],
          [
            "l<sub>ij</sub> = (a<sub>ij</sub> − ∑<sub>k&lt;j</sub> l<sub>ik</sub>l<sub>jk</sub>) / l<sub>jj</sub>, &nbsp; i&gt;j",
            "For every row i>j, subtract the already-explained dot product, then normalize by the new pivot.",
          ],
        ],
        resultTitle: "Dependency exposed",
        result:
          "Column j cannot be computed before columns 0,…,j−1, but all rows i>j inside the newly opened column are mutually parallel once lⱼⱼ is known.",
      },
      {
        kicker: "02 · LIFT THE RECURRENCE TO BLOCKS",
        title: "The Schur complement is the blocked recurrence",
        lead:
          "Replacing scalars by submatrices does not change the mathematics. It turns dot products into matrix products—the form on which GPUs are efficient.",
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
            "Factor the diagonal block: L₀₀ = chol(A₀₀).",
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
        kicker: "03 · MAP ALGEBRA TO THE GPU",
        title: "POTRF, TRSM, SYRK, and GEMM form a dependency grammar",
        lead:
          "A blocked formula becomes a GPU schedule only after we state which output tile each operation owns and which earlier tiles it consumes.",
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
        resultTitle: "The visualization’s meaning",
        result:
          "A node in the task graph is a mathematical dependency, not necessarily a physical kernel launch. Production code may fuse several nodes without changing the partial order.",
      },
      {
        kicker: "04 · TURN A SMALL SOLVE INTO MATMUL",
        title: "Invert the tiny pivot block once, reuse it as GEMM",
        lead:
          "Triangular solve is mathematically natural, but a small fixed pivot block can be more efficient when its inverse is produced once and consumed by many matrix multiplications.",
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
          "The inverse trick is justified only for a small, controlled block. It buys regular Tensor Core work while the reconstruction check catches unacceptable error amplification.",
      },
      {
        kicker: "05 · PARALLELIZE THE CAUSAL RECURRENCE",
        title: "Damped Newton waves trade exact seriality for residual correction",
        lead:
          "A second route views Cholesky as solving F(L)=LLᵀ−A=0. It updates many entries of L together, then remeasures the residual before the next wave.",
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
        resultTitle: "What is learned and what is guaranteed",
        result:
          "Damping coefficients are performance-tuned route parameters. The invariant A≈LLᵀ, positive diagonal, finite values, and zero upper triangle remains the correctness authority.",
      },
      {
        kicker: "06 · CONTROL MIXED-PRECISION ERROR",
        title: "Causal panels assign precision by error age",
        lead:
          "Large matrices are updated panel by panel. A contribution created far in the past will be remeasured many times; a new contribution near the current pivot has almost no opportunity to be corrected.",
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
          "Precision follows causal sensitivity, not a blanket dtype rule. Shape dispatch and residual gates select among persistent leaves, inverse/GEMM panels, damped waves, and guarded mixed-precision paths.",
      },
    ],
  },
  qr: {
    progress: "HOUSEHOLDER QR · THE SHAPE-OF-WORK PROBLEM",
    title: "A chain of mirrors becomes two wide matrix multiplies.",
    subtitle:
      "Reflector j is defined by the column left behind by reflectors 0,…,j−1, so the panel is a causal chain. The escape is exact composition: once a panel is known, all trailing columns can receive the same transformation together.",
    question:
      "Reflectors are dependent. How can their finished action become matrix-shaped without changing the transformation?",
    framing: [
      {
        label: "01 · MATHEMATICAL TRUTH",
        title: "Each mirror is chosen from the column produced before it",
        detail: "A Householder reflector preserves length while sending the active column tail to one axis. The next reflector cannot be known until that update finishes.",
        math: "H_jx_j=§alpha_je_1,§qquad H_j^{§mathsf T}H_j=I",
      },
      {
        label: "02 · ALGEBRAIC ESCAPE",
        title: "Completed mirrors have one compact representation",
        detail: "The panel’s ordered product is exactly Qₚ = I − VTVᵀ. T is not decorative notation; it carries the cross-terms created when reflectors compose.",
        math: "Q_p=H_0H_1§cdots H_{b-1}=I-VTV^{§mathsf T}",
      },
      {
        label: "03 · PARALLEL FORM",
        title: "The same geometry becomes a GEMM sandwich",
        detail: "Panel generation stays narrow, but every trailing column is independent under the finished Qₚ. Projection and lift become two wide matrix multiplies.",
        math: "C§leftarrow C-V[T^{§mathsf T}(V^{§mathsf T}C)]",
      },
    ],
    storyTitle: "Build the mirror before naming the machinery",
    storyIntro:
      "Start with a vector and its target on the same sphere. The stable chord creates one reflector; repeated reflectors expose the serial panel and the exact compact-WY escape.",
    equation: "A = QR,&nbsp;&nbsp; Q<sup>T</sup>Q = I",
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
        kicker: "01 · BUILD ONE REFLECTOR",
        title: "A rank-one orthogonal map zeros an entire column tail",
        lead:
          "At column j, QR needs an orthogonal transformation that maps the active vector x to the first coordinate axis without changing its norm.",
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
        kicker: "02 · COMPOSE THE REFLECTORS",
        title: "QR is a causal chain with a compact representation",
        lead:
          "Reflector j depends on the column produced by reflectors 0,…,j−1. That makes panel generation serial, but the resulting orthogonal map need not be materialized as a dense matrix.",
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
        kicker: "03 · BLOCK THE FAR UPDATE",
        scope: "PANEL REPRESENTATION",
        title: "Blocked QR finishes b dependent reflectors, then updates C once",
        lead:
          "Blocking chooses how many dependent reflectors share one trailing update. Compact WY collects their finished product into Qₚ = I−VTVᵀ, so C is read by matrix multiplies instead of b separate rank-one passes.",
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
        derivationLabel: "BLOCKED APPLY",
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
        kicker: "04 · RECURSE INSIDE THE PANEL",
        scope: "PANEL SCHEDULE",
        title: "Recursive QR builds that same b-reflector panel from smaller leaves",
        lead:
          "Recursion does not create a second QR algorithm. It changes how the same blocked panel is constructed: factor the left leaf, update the right leaf, factor it, then compose the two compact-WY factors.",
        body: [
          "The right panel cannot be factored until the left transform has been applied, so recursion does not erase the mathematical dependency. It does package work into cache- and register-friendly subproblems and creates reusable matrix-multiply shapes at each merge.",
          "The off-diagonal block of T is forced by multiplying (I−V₀T₀V₀ᵀ)(I−V₁T₁V₁ᵀ) and matching the result to I−VTVᵀ. This is an exact composition, not a heuristic fusion.",
        ],
        specialDiagram: "qr-panel-strategies",
        derivationLabel: "RECURSIVE COMPOSITION",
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
        kicker: "05 · FOLLOW THE REAL n=352 ROUTE",
        scope: "PRODUCTION BOUNDARIES",
        title: "One blocked panel becomes a concrete kernel-and-library DAG",
        lead:
          "The current n=352 path turns the blocked equations into four observable boundaries: a 128-column panel megakernel, Gram and compact-T construction, a three-matmul far update, and a terminal 224-column megakernel.",
        body: [
          "The first two-CTA cluster emits compact H and τ plus both FP32 and FP16 views of V. The Gram uses FP16 V operands with FP32 accumulation/output; a specialized kernel builds diagonal blocks of the apply-oriented T_apply, and bmm/baddbmm completes its cross block.",
          "The far apply is explicit: FP32 V forms VᵀC, T_apply couples that workspace, then FP16 V and a converted workspace feed the final baddbmm with FP32 output. The remaining 224×224 square is terminal, so its megakernel emits compact H and τ without another external far update. These are real source boundaries, not PLASMA task names.",
        ],
        derivationLabel: "SOURCE-BACKED ROUTE",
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
        kicker: "06 · GUARD THE FAST LARGE-SHAPE ROUTE",
        title: "The n=4096 fast path is authorized before it runs",
        lead:
          "For the fixed (batch=2,n=4096) case, a sampled input-profile gate decides whether a Gram/CholeskyQR-style micro-panel route is allowed. The gate is a shape-specific source predicate, not a computed condition-number estimate or proof of conditioning.",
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
        derivationLabel: "FAST-PATH DOMAIN",
        resultTitle: "Production principle",
        result:
          "Use the algebraically cheaper route only inside its guarded input domain. Here the fallback happens before the specialized solve; output correctness is still judged independently against the public compact-QR contract.",
      },
    ],
  },
  eigh: {
    progress: "SYMMETRIC EIGH · THE COUPLING PROBLEM",
    title: "Preserve the spectrum. Change the dependency graph.",
    subtitle:
      "A dense symmetric eigenproblem couples every coordinate to every other coordinate. There is no single wide kernel to reveal. The strategy is scientific: preserve the answer while repeatedly changing the representation until independent work appears.",
    question:
      "How do we split a globally coupled eigenproblem without changing a single eigenvalue?",
    framing: [
      {
        label: "01 · MATHEMATICAL TRUTH",
        title: "The spectrum belongs to the transformation, not its coordinates",
        detail: "An orthogonal similarity rotates the coordinate frame while preserving eigenvalues. That freedom lets us simplify A without solving it yet.",
        math: "A'=H^{§mathsf T}AH,§qquad §lambda_i(A')=§lambda_i(A)",
      },
      {
        label: "02 · ALGEBRAIC ESCAPE",
        title: "Dense all-to-all coupling collapses into a chain",
        detail: "Householder similarities remove long-range interactions until only the diagonal and first off-diagonals remain: a tridiagonal T with the same spectrum.",
        math: "T=Q_H^{§mathsf T}AQ_H",
      },
      {
        label: "03 · PARALLEL FORM",
        title: "Cut the chain, solve children, reconnect with rank one",
        detail: "Independent leaves run concurrently. Each merge is only D + ρzzᵀ, whose eigenvalues are bracketed scalar roots; Qₕ then carries the vectors home.",
        math: "T§to(T_1§oplus T_2)+§rho uu^{§mathsf T}§to D+§rho zz^{§mathsf T}",
      },
    ],
    storyTitle: "Turn a dense landscape into a parallel tree",
    storyIntro:
      "See the same spectral object in three representations: a quadratic landscape, a nearest-neighbor chain, and independent children joined by one rank-one patch.",
    equation: "AQ = QΛ,&nbsp;&nbsp; Q<sup>T</sup>Q = I",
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
        kicker: "01 · DEFINE THE INVARIANT",
        title: "The answer is a subspace, not a unique array",
        lead:
          "For real symmetric A, the spectral theorem guarantees an orthonormal basis of eigenvectors. It also explains why a valid output can differ elementwise from a reference.",
        body: [
          "If q is an eigenvector, then −q is equally valid. If several eigenvalues are equal, any orthogonal rotation of their eigenvectors spans the same invariant subspace. Sorting eigenvalues removes permutation ambiguity but cannot remove sign or clustered-subspace ambiguity.",
          "The checker must therefore test the defining equations. A small spectral residual says each returned vector behaves like an eigenvector; a small orthogonality defect says those vectors form a stable basis.",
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
        kicker: "02 · REDUCE WITHOUT CHANGING EIGENVALUES",
        title: "Householder similarity turns dense A into tridiagonal T",
        lead:
          "A symmetric matrix can be simplified one column at a time using the same reflector geometry as QR, but the reflector must act from both sides to preserve symmetry.",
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
        kicker: "03 · DIVIDE THE TRIDIAGONAL PROBLEM",
        title: "Cuppen’s cut leaves two solves plus one rank-one patch",
        lead:
          "A tridiagonal matrix can be cut at one off-diagonal entry. The two halves become independent, and the removed coupling is represented exactly as a rank-one update.",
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
        kicker: "04 · DERIVE THE SECULAR EQUATION",
        title: "Each merged eigenvalue is a root between two poles",
        lead:
          "The eigenproblem for D+ρzzᵀ can be reduced to a scalar rational equation. Its pole structure supplies brackets, while the eigenvector follows from the same derivation.",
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
        kicker: "05 · BACK-TRANSFORM AND CERTIFY",
        title: "Eigenvectors traverse the tree, then the Householder basis",
        lead:
          "The secular solver returns eigenvectors in the child-eigenbasis. They must be composed through every divide-and-conquer merge and then mapped from tridiagonal space back to the original dense matrix.",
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
        kicker: "06 · PRODUCTION USES GUARDED ROUTES",
        title: "A batch-wide bitmask drives ordered eigensolver dispatch",
        lead:
          "The textbook three-stage route explains the mathematics. The production n=512 dispatcher instead summarizes the whole batch on device, exposes one bitmask to Python, and selects a guarded shortcut or the general solver.",
        body: [
          "Three Triton launches compute row summaries, reduce them to five scalars per matrix, and then reduce the batch to one heuristic route bitmask. The bitmask consumes trace, Frobenius energy, the min/max row energy, and four sampled off-diagonal entries; max row L1 is retained as scale metadata for later paths. flags.item() makes the bitmask host-visible.",
          "Python evaluates the resulting bit tests in source order. A shortcut may return directly; the clustered candidate can decline and fall through to the general solver. These are source-specific admissions, not proofs of matrix structure. Some specialist paths apply route-specific checks or repairs; the four-probe shortcut has no shared internal certificate. The public contract remains authoritative.",
        ],
        specialDiagram: "eigh-certified-portfolio",
        derivationLabel: "SOURCE-BACKED DISPATCH LOGIC",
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

const HERO_MATH = {
  cholesky: "§source{A}=§solve{L}§solve{L}^{§mathsf T}",
  qr: "§begin{aligned}§source{A}&=§law{Q}§solve{R}§§§law{Q}^{§mathsf T}§law{Q}&=I§end{aligned}",
  eigh: "§begin{aligned}§source{A}§solve{Q}&=§solve{Q}§law{§Lambda}§§§solve{Q}^{§mathsf T}§solve{Q}&=I§end{aligned}",
};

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
      "§operatorname{route}(§source A)=§begin{cases}§operatorname{Gram/CholeskyQR},&g_{§mathrm{sample}}(A)§§§operatorname{torch.geqrf},&§text{otherwise}§end{cases}",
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
      "§known §phi=§operatorname{bitmask}§left(§operatorname{tr}A,§lVert A§rVert_F^2,§min_i e_i,§max_i e_i,§operatorname{samples}_4(A)§right)",
      "§operatorname{route}=§operatorname{dispatch}(n,§operatorname{batch},§known{§phi.§operatorname{item}()})",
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
    if (!tutorial.question || tutorial.framing?.length !== 3 || !tutorial.storyTitle || !tutorial.storyIntro) {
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

function matrixRegionClass(region, row, column) {
  const pivot = 2;
  let focus = false;
  let secondary = false;
  let zero = false;
  switch (region) {
    case "entry": focus = row === 4 && column === pivot; secondary = column < pivot && row >= column; break;
    case "row-history": focus = row === pivot && column < pivot; secondary = row === pivot && column === pivot; break;
    case "pivot": case "tile-pivot": focus = row === pivot && column === pivot; secondary = column < pivot && row >= column; break;
    case "column": case "tile-column": focus = column === pivot && row > pivot; secondary = row === pivot && column === pivot; break;
    case "partition": focus = row < 2 && column < 2; secondary = row >= 2 && column < 2; break;
    case "block00": case "small-block": case "gram": focus = row < 2 && column < 2; break;
    case "block10": focus = row >= 2 && column < 2; secondary = row < 2 && column < 2; break;
    case "trailing": focus = row >= 2 && column >= 2; secondary = column < 2; break;
    case "diag": case "spectrum": focus = row === column; break;
    case "lower": focus = row >= column; zero = row < column; break;
    case "history": focus = column < 2 && row >= column; secondary = row >= 2 && column >= 2; break;
    case "vector": focus = column === 0; break;
    case "tail": focus = column === 0 && row > 0; secondary = row === 0 && column === 0; break;
    case "zero-column": focus = column === 0 && row === 0; zero = column === 0 && row > 0; secondary = column > 0; break;
    case "upper-progress": focus = row <= column && row <= pivot; zero = column <= pivot && row > column; secondary = column > pivot; break;
    case "upper": focus = row <= column; zero = row > column; break;
    case "packed": focus = row <= column; secondary = row > column; break;
    case "wy-panel": case "left-panel": focus = column < 2 && row >= column; secondary = column >= 2; break;
    case "right-panel": focus = column >= 2 && column < 4 && row >= column - 2; secondary = column < 2; break;
    case "panel-vt": focus = (column < 2) || (row < 2 && column >= 4); secondary = !focus; break;
    case "rect-top": focus = row < 2 && column < 4; zero = !focus; break;
    case "rect-left": focus = column < 4; zero = !focus; break;
    case "tile-row": focus = row === pivot && column > pivot; secondary = row === pivot && column === pivot; break;
    case "full": case "dense": case "eigenvectors": focus = true; break;
    case "symmetric": focus = row === column || Math.abs(row - column) === 1; secondary = row !== column; break;
    case "band": focus = Math.abs(row - column) <= 1; zero = Math.abs(row - column) > 1; break;
    case "split": focus = (row < 3 && column < 3) || (row >= 3 && column >= 3); zero = !focus; break;
    case "split-edge":
      focus = (row < 3 && column < 3) || (row >= 3 && column >= 3);
      secondary = (row === 2 && column === 3) || (row === 3 && column === 2);
      zero = !focus && !secondary;
      break;
    case "diagonal-rank1": focus = row === column; secondary = row !== column; break;
    case "route": focus = (row < 2) || (row >= 2 && row < 4 && column < 3); secondary = !focus; break;
    default: focus = true;
  }
  return zero ? " matrix-map-zero" : focus ? " matrix-map-focus" : secondary ? " matrix-map-secondary" : "";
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
    if (mode === "resident" || mode === "data") classes.push("is-hot");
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
    '<div class="kernel-matrix-heading"><div><span>MATRIX OBJECT</span><strong>' +
      escapeMarkup(microscope.matrix.title) + '</strong></div><p>' + escapeMarkup(microscope.matrix.subtitle) + "</p></div>" +
    '<div class="kernel-matrix-frame kernel-matrix-' + algorithm + '" style="--matrix-columns:' + columns + ';--matrix-rows:' + rows + '">' +
      '<span class="kernel-matrix-axis is-column-axis">' + escapeMarkup(microscope.matrix.columnLabel) + "</span>" +
      '<span class="kernel-matrix-axis is-row-axis">' + escapeMarkup(microscope.matrix.rowLabel) + "</span>" +
      '<div class="kernel-matrix-grid" role="img" aria-label="' + escapeMarkup(microscope.matrix.title) + '">' + cells + "</div>" +
      kernelMatrixAnnotations(algorithm) +
    "</div>"
  );
}

function kernelWarpChips(count, owner, selectedIndex = -1) {
  return Array.from({ length: count }, (_, index) => (
    '<i data-kernel-warp="' + owner + (index === selectedIndex ? " selected" : "") + '">' +
      "W" + index + "</i>"
  )).join("");
}

function kernelOwnerMarkup(algorithm) {
  if (algorithm === "cholesky") {
    return (
      '<div class="kernel-owner-diagram kernel-owner-cholesky">' +
        '<article class="kernel-cta-card"><header><span>ONE SOFTWARE CTA</span><strong>256 threads · 8 warps</strong></header>' +
          '<div class="kernel-warp-group is-consumer"><div><b>CONSUMERS</b><span>tid 0–127</span></div>' + kernelWarpChips(4, "consumer") + "</div>" +
          '<div class="kernel-warp-group is-producer"><div><b>PRODUCERS</b><span>tid 128–255</span></div>' + kernelWarpChips(4, "producer") + "</div>" +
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
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">→</span>');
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
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">→</span>');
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
    ].join('<span class="kernel-memory-arrow" aria-hidden="true">→</span>');
    sync = '<div data-kernel-node="ready" class="kernel-sync-token"><b>PANEL BARRIER</b><span>4-reflector update is visible</span></div>' +
      '<div class="kernel-sync-token"><b>ROUTE BOUNDARY</b><span>solver and WY replay launch later</span></div>';
    off = '<div class="kernel-inactive-units"><span>TENSOR CORE <b>OFF</b></span><span>TMA <b>OFF</b></span><span>TMEM <b>OFF</b></span></div>';
  }
  return (
    '<section class="kernel-memory-diagram"><header><span>LOGICAL DATA PATH · SOURCE DERIVED</span><b>Not a physical SM floorplan</b></header>' +
      '<div class="kernel-memory-flow">' + nodes + "</div>" +
      '<div class="kernel-sync-row">' + sync + "</div>" + off +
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
  const initial = microscope.phases[0];
  const phaseButtons = microscope.phases.map((phase, index) => (
    '<button type="button" role="tab" data-kernel-phase="' + index + '" aria-selected="' + (index === 0) + '">' +
      '<span>' + String(index + 1).padStart(2, "0") + '</span><b>' + escapeMarkup(phase.short) +
      '</b><small>' + escapeMarkup(phase.question) + "</small></button>"
  )).join("");
  return (
    '<section id="kernel-focus" class="kernel-focus kernel-microscope-section" data-kernel-algorithm="' + algorithm + '" data-kernel-phase-index="0">' +
      '<header class="kernel-focus-header">' +
        '<div><p class="section-label">SOURCE-BACKED KERNEL MICROSCOPE</p><h2>' + microscope.thesis + "</h2></div>" +
        '<p>' + microscope.intro + "</p>" +
      "</header>" +
      '<article class="kernel-microscope">' +
        '<header class="kernel-microscope-title"><div><span>' + microscope.caseLabel + '</span><code>' +
          sourceIdentifierMarkup(microscope.kernel) + '</code></div><p>One representative kernel, opened all the way down to its synchronization contract.</p></header>' +
        '<ol class="kernel-route-strip" aria-label="Actual production route">' + kernelRouteMarkup(microscope) + "</ol>" +
        '<dl class="kernel-fact-rail">' + kernelFactRailMarkup(microscope) + "</dl>" +
        '<nav class="kernel-phase-tabs" role="tablist" aria-label="Kernel microscope layers">' + phaseButtons + "</nav>" +
        '<div class="kernel-microscope-body">' +
          '<div class="kernel-stage">' +
            '<section id="kernel-matrix-zone" class="kernel-matrix-zone">' + kernelMatrixMarkup(algorithm, initial.matrixMode) + "</section>" +
            '<section class="kernel-owner-zone"><header><span>CTA / WARP / LANE OWNERSHIP</span><b>Logical ownership from source</b></header>' +
              kernelOwnerMarkup(algorithm) + "</section>" +
            kernelMemoryMarkup(algorithm) +
          "</div>" +
          '<aside class="kernel-phase-detail" role="tabpanel">' +
            '<div class="kernel-phase-index"><span id="kernel-phase-number">01 / 05</span><b id="kernel-phase-question">' + escapeMarkup(initial.question) + "</b></div>" +
            '<h3 id="kernel-phase-title">' + escapeMarkup(initial.title) + "</h3>" +
            '<p id="kernel-phase-summary">' + escapeMarkup(initial.summary) + "</p>" +
            '<div id="kernel-phase-math" class="kernel-phase-math">' + mathMarkup(initial.math, escapeMarkup(initial.fallback)) + "</div>" +
            '<dl class="kernel-phase-facts">' +
              '<div><dt>THREAD OWNERSHIP</dt><dd id="kernel-phase-ownership">' + escapeMarkup(initial.ownership) + "</dd></div>" +
              '<div><dt>DATA MOVEMENT</dt><dd id="kernel-phase-movement">' + escapeMarkup(initial.movement) + "</dd></div>" +
              '<div><dt>STATE ADVANCES WHEN</dt><dd id="kernel-phase-advance">' + escapeMarkup(initial.advance) + "</dd></div>" +
            "</dl>" +
            '<div class="kernel-code-landmark"><span>CONDENSED SOURCE LANDMARK</span><pre id="kernel-phase-code"><code>' + escapeMarkup(initial.code) + "</code></pre></div>" +
            '<p class="kernel-evidence-boundary"><b>EVIDENCE BOUNDARY</b> Source proves logical ownership, buffers, instructions, and synchronization. Without an Nsight trace, this diagram does not claim CTA→SM placement, occupancy, achieved bandwidth, or phase timing.</p>' +
          "</aside>" +
        "</div>" +
        '<footer class="kernel-microscope-footer"><div class="kernel-hardware-legend">' + kernelLegendMarkup(microscope) + "</div>" +
          '<nav><a href="' + microscope.definitionUrl + '" target="_blank" rel="noreferrer">' + escapeMarkup(microscope.definitionLabel) + '</a><a href="' + microscope.launchUrl + '" target="_blank" rel="noreferrer">' + escapeMarkup(microscope.launchLabel) + '</a><a href="' + microscope.routeUrl + '" target="_blank" rel="noreferrer">' + escapeMarkup(microscope.routeLabel) + "</a></nav></footer>" +
      "</article>" +
    "</section>"
  );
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
  root.querySelector("#kernel-phase-number").textContent = String(index + 1).padStart(2, "0") + " / 05";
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
  if (typeset) queueMathTypeset(formula);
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
  renderKernelMicroscopePhase(algorithm, 0, false);
}

function matrixStateGrid(snapshot, annotation) {
  if (snapshot.kind === "descriptor") {
    const rows = snapshot.descriptor.map(([key, value]) => `
      <div><span>${key}</span><b>${richMath(value)}</b></div>
    `).join("");
    return `
      <div class="matrix-state-visual matrix-state-visual-descriptor">
        <div class="matrix-descriptor">
          <strong>DATA OBJECT · NOT A MATRIX ITERATE</strong>
          <div>${rows}</div>
        </div>
      </div>
    `;
  }
  const values = snapshot.values;
  const format = window.MatrixWorkedStates.format;
  const region = snapshot.region || annotation.region;
  const columns = values[0].length;
  const columnLabels = Array.from({ length: columns }, (_, column) => `<span>${column}</span>`).join("");
  const rows = values.map((rowValues, row) => {
    const cells = rowValues.map((value, column) => {
      const rendered = format(value);
      const compact = rendered.length >= 5 ? " matrix-map-compact" : "";
      return `<span class="matrix-map-cell${matrixRegionClass(region, row, column)}${compact}">${rendered}</span>`;
    }).join("");
    return `<div class="matrix-state-row"><b>${row}</b><div class="matrix-state-values" style="--matrix-columns:${columns}">${cells}</div></div>`;
  }).join("");
  return `
    <div class="matrix-state-visual">
      <div class="matrix-axis-caption"><span>i ↓</span><b>column j →</b></div>
      <div class="matrix-column-labels" style="--matrix-columns:${columns}"><i></i>${columnLabels}</div>
      <div class="matrix-map-grid">${rows}</div>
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
    <figure class="matrix-map matrix-map-${annotation.tone}">
      <div class="matrix-state-identity">
        <div class="matrix-state-title">${mathMarkup(snapshot.tex, snapshot.fallback, true)}<b>${snapshot.badge}</b></div>
        <div class="matrix-state-detail">${richMath(snapshot.detail)}</div>
      </div>
      ${matrixStateGrid(snapshot, annotation)}
      <figcaption>
        <div class="matrix-map-object">
          ${mathMarkup(annotation.object, decodeTex(annotation.object), true)}
          <span>${richMath(annotation.label)}</span>
        </div>
      </figcaption>
    </figure>
  `;
}

const STORIES = {
  cholesky: [
    {
      label: "BEAT 1 · THE CONTRACT",
      title: "Recover the one triangular coordinate system with positive lengths",
      copy:
        "A symmetric positive-definite matrix stores a consistent set of inner products. Cholesky asks for the unique lower-triangular L with positive diagonal whose rows reproduce those inner products.",
      math: "§source A=§solve L§solve L^{§mathsf T},§qquad §solve{§ell_{jj}}>0",
      cue: "The positive diagonal removes the sign ambiguity; we are recovering lengths, not choosing arbitrary square roots.",
    },
    {
      label: "BEAT 2 · THE DEPENDENCY",
      title: "Previous columns explain part of the new vector",
      copy:
        "At pivot j, directions 0,…,j−1 already exist. Their projections contribute the orange length. The only genuinely new information is the component perpendicular to that known span.",
      math: "§source{a_{jj}}=§known{§sum_{k§lt j}§ell_{jk}^{2}}+§error{§text{unexplained energy}}",
      mathLines: [
        "§error{r_j^2}=§source{a_{jj}}-§known{§sum_{k§lt j}§ell_{jk}^{2}}",
        "§source{a_{jj}}=§known{§sum_{k§lt j}§ell_{jk}^{2}}+§error{r_j^2}",
      ],
      cue: "This is Pythagoras in a growing orthogonal coordinate system.",
    },
    {
      label: "BEAT 3 · THE UNLOCK",
      title: "The pivot is the length of the residual",
      copy:
        "Subtract the energy already explained by old directions. What remains is a squared length, so the positive square root is not an arbitrary recipe—it is the new orthogonal component’s length.",
      math: "§solve{§ell_{jj}}=§sqrt{§error{§source{a_{jj}}-§known{§sum_{k§lt j}§ell_{jk}^{2}}}}",
      cue: "Positive definiteness says this residual length is real and nonzero.",
    },
    {
      label: "BEAT 4 · THE FAN-OUT",
      title: "One new direction opens many projections at once",
      copy:
        "After ℓⱼⱼ is known, every later vector can project onto direction j independently. That is the fan-out: one causal pivot followed by a wide parallel frontier.",
      math: "§solve{§ell_{ij}}=§frac{§error{§source{a_{ij}}-§known{§sum_{k§lt j}§ell_{ik}§ell_{jk}}}}{§solve{§ell_{jj}}},§qquad i§gt j",
      mathLines: [
        "§error{r_{ij}}=§source{a_{ij}}-§known{§sum_{k§lt j}§ell_{ik}§ell_{jk}}",
        "§solve{§ell_{ij}}=§frac{§error{r_{ij}}}{§solve{§ell_{jj}}},§qquad i§gt j",
      ],
      cue: "Serial depth lives in the pivots; throughput lives in the projection frontier.",
    },
    {
      label: "BEAT 5 · THE BLOCKED FORM",
      title: "The Schur complement turns the frontier into matrix multiplication",
      copy:
        "Group several completed columns into L₁₀. Their entire contribution to the unfinished matrix is the rank-b product L₁₀L₁₀ᵀ. Subtract it once, and the same Cholesky problem remains on a smaller SPD matrix.",
      math: "§error S=§source A_{11}-§known L_{10}L_{10}^{§mathsf T}=§solve L_{11}L_{11}^{§mathsf T}",
      mathLines: [
        "§error S=§source A_{11}-§known L_{10}L_{10}^{§mathsf T}",
        "§error S=§solve L_{11}L_{11}^{§mathsf T}",
      ],
      cue: "Blocking does not approximate the recurrence. It reveals where the cubic work is a two-dimensional SYRK/GEMM update.",
    },
  ],
  qr: [
    {
      label: "BEAT 1 · THE GEOMETRIC GOAL",
      title: "Move a column onto an axis without changing its length",
      copy:
        "The active column tail is a vector x. QR wants an orthogonal map that sends x to ±‖x‖e₁. Both endpoints lie on the same circle because orthogonal transformations preserve length.",
      math: "§source x§longmapsto §solve §beta e_1,§qquad |§solve §beta|=§lVert §source x§rVert_2",
      cue: "Zeroing coordinates is a geometric motion, not a sequence of unrelated arithmetic tricks.",
    },
    {
      label: "BEAT 2 · THE STABLE MIRROR",
      title: "Aim for the far endpoint so the normal survives rounding",
      copy:
        "The difference u=x−βe₁ is normal to the mirror. Choose β with the opposite sign from x₁: the chord stays long instead of nearly cancelling, so its direction remains measurable in floating point.",
      math: "§solve §beta=-§operatorname{copysign}(§lVert §source x§rVert_2,x_1),§qquad §solve u=§source x-§solve §beta e_1",
      mathLines: [
        "§solve §beta=-§operatorname{copysign}(§lVert §source x§rVert_2,x_1)",
        "§solve u=§source x-§solve §beta e_1",
      ],
      cue: "The famous sign rule is not a trick; it is the geometry of choosing the numerically visible chord.",
    },
    {
      label: "BEAT 3 · THE CAUSAL CHAIN",
      title: "The next mirror sees the matrix left by the previous one",
      copy:
        "H₀ zeros the first column tail, but it also changes every trailing column. Only after that update can H₁ be constructed from the new second column. Panel generation is therefore genuinely ordered.",
      math: "§known A^{(j+1)}=H_j§source A^{(j)},§qquad §source A^{(0)}=A,§quad §solve A^{(n-1)}=R",
      mathLines: [
        "§known A^{(j+1)}=H_j§source A^{(j)}",
        "§source A^{(0)}=A,§qquad §solve A^{(n-1)}=R",
      ],
      cue: "This dependency—not launch overhead—is the serial floor that an implementation must respect.",
    },
    {
      label: "BEAT 4 · THE ALGEBRAIC ESCAPE",
      title: "A finished panel of mirrors becomes one compact motion",
      copy:
        "Multiplying reflectors creates cross-terms, so stacking their normals in V is not enough. The small triangular T records exactly those interactions and gives the identity Qₚ=I−VTVᵀ.",
      math: "§law{H_0H_1§cdots H_{b-1}}=§law{I-§solve V§solve T§solve V^{§mathsf T}}",
      cue: "A new symbol earns its place only because composition produces information that V alone cannot carry.",
    },
    {
      label: "BEAT 5 · THE MATRIX-SHAPED WORK",
      title: "Every trailing column now receives the same GEMM sandwich",
      copy:
        "Once V and T are fixed, the columns of C no longer depend on one another. Project all of them into the reflector basis, apply the tiny coupling, then lift the correction back in two wide matrix multiplies.",
      math: "§source C§leftarrow §source C-§solve V[§solve T^{§mathsf T}(§solve V^{§mathsf T}§source C)]",
      cue: "The panel stays serial because the mathematics says so; the wide trailing update becomes the work the GPU is built to reuse.",
    },
  ],
  eigh: [
    {
      label: "BEAT 1 · THE SPECTRAL OBJECT",
      title: "A symmetric matrix draws a quadratic landscape",
      copy:
        "For every unit direction x, the number xᵀAx is the height of the quadratic form. In two dimensions its level sets are ellipses. The special directions where the ellipse stops mixing coordinates are eigenvectors.",
      math: "§law{§mathcal R_A(x)}=§frac{x^{§mathsf T}§source A x}{x^{§mathsf T}x}",
      cue: "Eigenvectors are the landscape’s intrinsic axes; eigenvalues are its curvatures along them.",
    },
    {
      label: "BEAT 2 · THE INVARIANT MOVE",
      title: "An orthogonal similarity rotates the coordinate frame",
      copy:
        "Multiplying by H on both sides expresses the same quadratic landscape in a rotated basis. The picture does not stretch, so its eigenvalues cannot change.",
      math: "§error{A'}=§solve H^{§mathsf T}§source A§solve H,§qquad §law{§lambda_i(A')}=§law{§lambda_i(A)}",
      mathLines: [
        "§error{A'}=§solve H^{§mathsf T}§source A§solve H",
        "§law{§lambda_i(A')}=§law{§lambda_i(A)}",
      ],
      cue: "Two-sided Householder reduction is repeated coordinate rotation with controlled zeros.",
    },
    {
      label: "BEAT 3 · THE STRUCTURAL ESCAPE",
      title: "Tridiagonalization keeps only nearest-neighbor coupling",
      copy:
        "Each reflector removes long-range couplings from one row and column. After n−2 steps, the dense interaction graph becomes a chain while the spectrum remains untouched.",
      math: "§error T=§known{Q_H}^{§mathsf T}§source A§known{Q_H}",
      cue: "The dense problem is now an O(n)-storage structured problem.",
    },
    {
      label: "BEAT 4 · THE PARALLEL TREE",
      title: "Divide-and-conquer breaks the chain at one edge",
      copy:
        "Cutting one tridiagonal edge creates two independent child problems. The missing connection is exactly one rank-one update, so the merge becomes diagonal plus ρzzᵀ.",
      math: "§known{Q_c}^{§mathsf T}§error T§known{Q_c}=§known{D+§rho zz^{§mathsf T}}",
      cue: "Parallelism comes from independent children; the rank-one patch is the only reunion.",
    },
    {
      label: "BEAT 5 · THE CONTROLLED REUNION",
      title: "The merged eigenvalues interlace the poles",
      copy:
        "Every dᵢ is a pole of the secular function. For ρ>0 the curve rises monotonically across each gap, giving one root between adjacent poles and one root above the largest pole. Every root is bracketed rather than guessed.",
      math: "§law{f(§lambda)}=1+§rho§sum_i§frac{z_i^2}{d_i-§lambda}=0",
      mathLines: [
        "§law{f(§lambda)}=1+§rho§sum_i§frac{z_i^2}{d_i-§lambda}",
        "§law{f(§lambda)}=0",
      ],
      cue: "Interlacing turns a dense eigenvalue merge into safe one-dimensional root searches.",
    },
  ],
};

let trace = null;
let timer = null;
let storyFrame = 0;
let storyAlgorithm = "";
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
  const algorithm = $("algorithm").value;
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
  if (COLORS[kernel]) return COLORS[kernel];
  let hash = 0;
  for (const character of kernel) {
    hash = (hash * 31 + character.charCodeAt(0)) % 360;
  }
  return `hsl(${hash} 62% 58%)`;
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
  if (!element) return;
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
    const compact = window.matchMedia("(max-width: 680px)").matches;
    scope.querySelectorAll(".story-equation").forEach((element) =>
      fitMathBox(element, compact ? 22 : 24));
    scope.querySelectorAll(".hero-equation").forEach((element) =>
      fitMathBox(element, compact ? 28 : 32));
    scope.querySelectorAll(".problem-spine-equation").forEach((element) =>
      fitMathBox(element, compact ? 20 : 21));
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

function storyMathText(
  svg,
  x,
  y,
  tex,
  className = "story-svg-symbol",
  anchor = "start",
  width = 180,
) {
  const left = anchor === "middle" ? x - width / 2 : anchor === "end" ? x - width : x;
  const foreignObject = svgElement("foreignObject", {
    x: left,
    y: y - 28,
    width,
    height: 52,
    class: "story-math-object",
  });
  const label = document.createElementNS("http://www.w3.org/1999/xhtml", "div");
  label.className = "story-math-label " + className + " story-math-" + anchor;
  label.innerHTML = mathMarkup(tex, decodeTex(tex), true);
  foreignObject.append(label);
  svg.append(foreignObject);
  return foreignObject;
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
  for (let x = 40; x < 760; x += 40) {
    storyLine(svg, x, 0, x, 430, "story-grid-line");
  }
  for (let y = 30; y < 430; y += 40) {
    storyLine(svg, 0, y, 760, y, "story-grid-line");
  }
}

function drawCholeskyStory(svg, frame) {
  storyBase(svg);
  if (frame === 0) {
    storyText(svg, 175, 55, "given SPD matrix", "story-svg-title", "middle");
    storyText(svg, 585, 55, "recover positive-diagonal L", "story-svg-title", "middle");
    const aLabels = [["a_{00}", "a_{01}", "a_{02}"], ["a_{01}", "a_{11}", "a_{12}"], ["a_{02}", "a_{12}", "a_{22}"]];
    aLabels.forEach((row, i) => row.forEach((label, j) => {
      storyShape(svg, "rect", {
        x: 100 + j * 52,
        y: 100 + i * 52,
        width: 48,
        height: 48,
        class: "story-matrix-cell " + (i === j ? "story-source-cell" : ""),
      });
      storyMathText(svg, 124 + j * 52, 130 + i * 52, label, "story-matrix-label", "middle", 46);
    }));
    storyLine(svg, 292, 176, 421, 176, "story-solve story-draw", true);
    storyMathText(svg, 356, 150, "A=LL^{§mathsf T}", "story-svg-equation story-law", "middle", 150);
    const lLabels = [["§ell_{00}", "0", "0"], ["§ell_{10}", "§ell_{11}", "0"], ["§ell_{20}", "§ell_{21}", "§ell_{22}"]];
    lLabels.forEach((row, i) => row.forEach((label, j) => {
      const active = j <= i;
      storyShape(svg, "rect", {
        x: 478 + j * 52,
        y: 100 + i * 52,
        width: 48,
        height: 48,
        class: "story-matrix-cell " + (active ? (i === j ? "story-solve-cell" : "story-known-cell") : "story-zero-cell"),
      });
      storyMathText(svg, 502 + j * 52, 130 + i * 52, label, "story-matrix-label", "middle", 46);
    }));
    storyMathText(svg, 175, 321, "x^{§mathsf T}Ax>0", "story-svg-symbol story-source", "middle", 150);
    storyMathText(svg, 585, 321, "§ell_{00},§ell_{11},§ell_{22}>0", "story-svg-symbol story-solve", "middle", 190);
    storyText(svg, 380, 383, "symmetry + positive energy → one canonical triangular factor", "story-svg-caption", "middle");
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

  storyText(svg, 170, 55, "completed block column", "story-svg-title", "middle");
  storyText(svg, 575, 55, "unfinished Schur complement", "story-svg-title", "middle");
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
  storyText(svg, 584, 383, "independent lower-triangular output tiles", "story-svg-caption", "middle");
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
    storyText(svg, 380, 50, "each reflector is built from the matrix state before it", "story-svg-title", "middle");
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
    storyText(svg, 130, 354, "active tail x₀", "story-svg-caption story-error", "middle");
    storyText(svg, 356, 354, "row 0 frozen; build x₁", "story-svg-caption story-error", "middle");
    storyText(svg, 582, 354, "rows 0–1 frozen; build x₂", "story-svg-caption story-error", "middle");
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
    storyText(svg, 380, 375, "T is forced by composition; it is not an implementation ornament", "story-svg-caption", "middle");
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
  if (window.MathJax?.typesetClear) {
    window.MathJax.typesetClear([svg]);
  }
  if (algorithm === "cholesky") drawCholeskyStory(svg, frame);
  if (algorithm === "qr") drawQrStory(svg, frame);
  if (algorithm === "eigh") drawEighStory(svg, frame);
}

function renderStoryFrame(typeset = true) {
  const frames = STORIES[trace.algorithm];
  const frame = frames[storyFrame];
  const beatName = frame.label.split("·").slice(1).join("·").trim();
  $("story-label").textContent = String(storyFrame + 1).padStart(2, "0") + " / " +
    String(frames.length).padStart(2, "0") + " · " + beatName;
  $("story-title").textContent = frame.title;
  $("story-copy").innerHTML = richMath(frame.copy);
  $("story-cue").innerHTML = richMath(frame.cue);
  $("story-counter").textContent = "";
  const equationLines = frame.mathLines || [frame.math];
  $("story-equation").innerHTML = equationLines
    .map(
      (line) =>
        '<div class="story-equation-line">' +
        mathMarkup(line, decodeTex(line)) +
        "</div>",
    )
    .join("");
  $("story-dots").innerHTML = frames
    .map((_, index) =>
      '<button type="button" data-story-frame="' + index + '" class="' +
      (index === storyFrame ? "active" : "") +
      '" aria-label="Show picture ' + (index + 1) + '"></button>')
    .join("");
  $("story-prev").disabled = storyFrame === 0;
  $("story-next").textContent = storyFrame === frames.length - 1 ? "Replay diagrams ↺" : "Next diagram →";
  $("story-prev").onclick = () => {
    storyFrame = Math.max(0, storyFrame - 1);
    renderStoryFrame();
  };
  $("story-next").onclick = () => {
    storyFrame = storyFrame === frames.length - 1 ? 0 : storyFrame + 1;
    renderStoryFrame();
  };
  $("story-dots").querySelectorAll("button").forEach((button) => {
    button.onclick = () => {
      storyFrame = Number(button.dataset.storyFrame);
      renderStoryFrame();
    };
  });
  renderStoryGraphic(trace.algorithm, storyFrame);
  if (typeset) queueMathTypeset(document.querySelector(".story-player"));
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
    `${leaderboard.challenge}: GPU MODE B200 rank ${leaderboard.rank}, ${leaderboard.scoreMs.toFixed(6)} milliseconds, for ${leaderboard.account}`,
  );
  $("leaderboard-rank").textContent = `#${leaderboard.rank}`;
  $("leaderboard-challenge").textContent = leaderboard.challenge;
  $("leaderboard-account").textContent = leaderboard.account;
  $("leaderboard-score").textContent = `${leaderboard.scoreMs.toFixed(6)} ms`;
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

  $("tutorial-progress").textContent = tutorial.progress;
  $("tutorial-title").innerHTML = tutorial.title;
  $("tutorial-subtitle").innerHTML = richMath(tutorial.subtitle);
  $("tutorial-question").innerHTML = richMath(tutorial.question);
  $("tutorial-equation").innerHTML = mathMarkup(
    HERO_MATH[trace.algorithm],
    tutorial.equation,
  );
  $("tutorial-invariants").innerHTML = tutorial.invariants
    .map((item) => `<li>${richMath(item)}</li>`)
    .join("");
  $("problem-spine").innerHTML = tutorial.framing
    .map((stage) => (
      "<li>" +
        "<span>" + stage.label + "</span>" +
        "<h3>" + stage.title + "</h3>" +
        "<p>" + richMath(stage.detail) + "</p>" +
        '<div class="problem-spine-equation">' + mathMarkup(stage.math, decodeTex(stage.math), true) + "</div>" +
      "</li>"
    ))
    .join("");
  $("tutorial-toc").innerHTML = tutorial.chapters
    .map(
      (chapter, index) => `
        <a href="#lesson-${trace.algorithm}-${index + 1}">
          <span>${String(index + 1).padStart(2, "0")}</span>
          ${chapter.title}
        </a>
      `,
    )
    .join("");
  $("tutorial-toc").insertAdjacentHTML(
    "afterbegin",
    '<a class="toc-visual" href="#visual-story"><span>00</span>The core scientific problem</a>',
  );
  $("tutorial-toc").insertAdjacentHTML(
    "beforeend",
    '<a class="toc-kernel" href="#kernel-focus"><span>GPU</span>Source-backed kernel microscope</a>',
  );
  $("tutorial-toc").insertAdjacentHTML(
    "beforeend",
    '<a class="toc-evidence" href="#evidence"><span>DATA</span>Retained GB200 measurement</a>',
  );

  const notation = tutorial.notation
    .map(([symbol, meaning], index) => {
      const [texSource, role] = NOTATION_MATH[trace.algorithm][index];
      return (
        '<div class="notation-' + role + '">' +
          "<dt>" + mathMarkup(texSource, symbol, true) + "</dt>" +
          "<dd>" + richMath(meaning) + "</dd>" +
        "</div>"
      );
    })
    .join("");

  const chapters = tutorial.chapters
    .map((chapter, index) => {
      const body = chapter.body.map((paragraph) => `<p>${richMath(paragraph)}</p>`).join("");
      const stepVerbs = ["OBSERVE", "SEPARATE", "ISOLATE", "TRANSFORM", "CERTIFY"];
      const derivation = chapter.derivation
        .map(([equation, note], stepIndex) => {
          const annotation = MATRIX_STEP_MAPS[trace.algorithm][index][stepIndex];
          return (
            "<li>" +
            '<span class="derivation-step">' + (stepIndex + 1) + "</span>" +
            '<div class="derivation-algebra">' +
              '<span class="derivation-verb">' + stepVerbs[stepIndex] + "</span>" +
              '<div class="derivation-equation-shell">' +
                '<div class="derivation-equation">' +
                  mathMarkup(
                    TUTORIAL_MATH[trace.algorithm][index][stepIndex],
                    equation,
                  ) +
                "</div>" +
              "</div>" +
              '<p>' + richMath(note) + "</p>" +
            "</div>" +
            '<aside class="derivation-side">' +
              matrixMapMarkup(trace.algorithm, annotation, index, stepIndex) +
            "</aside>" +
            "</li>"
          );
        })
        .join("");
      const flow = chapter.flow
        ? `
          <div class="concept-flow" aria-label="Chapter operation flow">
            ${chapter.flow
              .map(
                ([label, title, detail]) => `
                  <div>
                    <span>${label}</span>
                    <strong>${richMath(title)}</strong>
                    <p>${richMath(detail)}</p>
                  </div>
                `,
              )
              .join("")}
          </div>
        `
        : "";
      const specialDiagram = chapter.specialDiagram
        ? chapterSpecialDiagram(chapter.specialDiagram)
        : "";
      const scope = chapter.scope
        ? '<span class="lesson-scope">' + escapeMarkup(chapter.scope) + "</span>"
        : "";

      return `
        <section class="lesson" id="lesson-${trace.algorithm}-${index + 1}">
          <header class="lesson-header">
            <p>${chapter.kicker}${scope}</p>
            <h2>${chapter.title}</h2>
            <div class="lesson-lead"><span class="lesson-lead-label">THE QUESTION</span>${richMath(chapter.lead)}</div>
          </header>
          <div class="lesson-prose">${body}</div>
          ${specialDiagram}
          <section class="derivation" aria-label="Step-by-step derivation">
            <header>
              <span>${escapeMarkup(chapter.derivationLabel || "DERIVATION")}</span>
            </header>
            <ol>${derivation}</ol>
          </section>
          ${flow}
          <aside class="chapter-result">
            <span>CHAPTER RESULT</span>
            <div><strong>${richMath(chapter.resultTitle)}</strong><p>${richMath(chapter.result)}</p></div>
          </aside>
        </section>
      `;
    })
    .join("");

  const storyMarkup =
    '<section id="visual-story" class="visual-story">' +
      '<header class="visual-story-header">' +
        "<div>" +
          '<p class="section-label">THE SCIENTIFIC STORY</p>' +
          "<h2>" + tutorial.storyTitle + "</h2>" +
        "</div>" +
        "<p>" + richMath(tutorial.storyIntro) + "</p>" +
      "</header>" +
      '<div class="story-player">' +
        '<div class="story-narrative">' +
          '<div class="story-progress"><span id="story-label"></span><b id="story-counter"></b></div>' +
          '<h3 id="story-title"></h3>' +
          '<p id="story-copy" class="story-copy"></p>' +
          '<div class="story-equation-shell"><div id="story-equation" class="story-equation"></div></div>' +
          '<aside><p id="story-cue"></p></aside>' +
          '<div class="story-controls">' +
            '<button id="story-prev" type="button">← Previous</button>' +
            '<div id="story-dots" class="story-dots" aria-label="Visual story frames"></div>' +
            '<button id="story-next" type="button">Next diagram →</button>' +
          "</div>" +
        "</div>" +
        '<div class="story-canvas">' +
          '<svg id="story-svg" viewBox="0 0 760 430" role="img" aria-label="Animated mathematical intuition"></svg>' +
          "<p>Diagram is conceptual; equations carry the exact statement.</p>" +
        "</div>" +
      "</div>" +
    "</section>";

  $("tutorial").innerHTML = `
    ${storyMarkup}
    <details class="notation-guide" aria-label="Notation used in this tutorial">
      <summary><span>SYMBOL GLOSSARY</span><p>Open only when a symbol first becomes necessary.</p></summary>
      <dl>${notation}</dl>
    </details>
    ${chapters}
    ${selectedKernelCasesMarkup(trace.algorithm)}
  `;
  if (storyAlgorithm !== trace.algorithm) {
    storyAlgorithm = trace.algorithm;
    storyFrame = 0;
  }
  renderStoryFrame(false);
  initializeKernelMicroscope(trace.algorithm);

  $("route-algorithm").textContent = trace.algorithm.toUpperCase();
  $("artifact-size").textContent = route.artifactSize;
  $("implementation").innerHTML = `
    <div class="route-explanation">
      <p class="route-summary">${richMath(route.summary)}</p>
      <p class="route-caveat"><strong>Teaching model versus production:</strong> ${richMath(route.caveat)}</p>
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
  queueMathTypeset(document.querySelector("main"));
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
      let color = "#3a3b35";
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
  for (const [level, items] of Object.entries(groups)) {
    items.forEach((item, index) => {
      positions[item.id] = {
        x: 55 + Number(level) * (780 / maxLevel),
        y: 45 + index * (340 / Math.max(1, items.length - 1)),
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
        stroke: "#4b4c45",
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
        stroke: "#77766a",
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
    "Generated scheduler output; compare idle gaps and makespan with lookahead";
}

function renderEigh() {
  const phases = [
    {
      name: "Reduction · A → T",
      detail: "Householder / compact-WY",
      behavior:
        "Orthogonal similarity compresses dense A to tridiagonal T; blocked transforms move more work toward GEMM.",
      color: "#303943",
    },
    {
      name: "Structured solve · T → S",
      detail: "divide-and-conquer / secular roots",
      behavior:
        "The tridiagonal problem has its own dependency structure; divide-and-conquer exposes independent leaves and merge levels.",
      color: "#39343f",
    },
    {
      name: "Back-transform · Q = QₕS",
      detail: "reflector replay + certificate",
      behavior:
        "Apply accumulated orthogonal transforms to S, then check spectral residual, ordering, and orthogonality.",
      color: "#303b37",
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
    $("takeaway-title").textContent = "Eigh: phases and roofline position are more honest than tiles";
    $("takeaway").textContent =
      "Separate reduction, the structured eigensolve, and back-transform before discussing each phase's BLAS level and roofline position. Without phase instrumentation, no timing percentages are invented.";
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
  }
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
  highlightBenchmark();
}

function rebuildModel() {
  trace = makeModelTrace();
  $("scrubber").value = 1;
  render();
}

const requestedAlgorithm = new URLSearchParams(window.location.search).get("algorithm");
if (requestedAlgorithm && ROUTES[requestedAlgorithm]) {
  $("algorithm").value = requestedAlgorithm;
}

$("algorithm").onchange = rebuildModel;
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
        [algorithm, await loadJson(`../results/gb200/${filename}`), local]
      )),
    ]);
    applyOnlineSnapshot(snapshot);
    renderLeaderboardCard();
    target.innerHTML = loaded
      .map(([algorithm, rows, local]) => {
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
          ? "LOCAL SUCCESSOR REPLAY"
          : "RETAINED REPOSITORY CAPTURE";
        const scoreLabel = local
          ? "ms · local successor mean geomean"
          : "ms · retained mean geomean";
        const alignmentNote = algorithm === "cholesky"
          ? `Cases #00–#14 below preserve the official <code>(batch, n, cond, seed)</code> ordering. GPU MODE exposes ${online.line_count.toLocaleString()} source lines but no source hash, so submission ${online.submission_id} is not claimed to be byte-identical to local artifact <code>${ROUTES.cholesky.hash.slice(0, 12)}…</code>.`
          : `The placement and online score identify submission ${online.submission_id}; the checked-in repository measurement below remains a separate evidence record.`;
        const postCompetition = ROUTES[algorithm].postCompetition;
        const postCompetitionCard = postCompetition
          ? `
            <section class="post-competition-card" aria-label="Post-competition Cholesky optimization">
              <header>
                <span>POST-COMPETITION SUCCESSOR</span>
                <strong>Reference-informed route optimization</strong>
              </header>
              <p>After the contest, large-shape routes were reworked using implementation ideas studied from other contestants' solutions, together with retained schedules and generated CUDA.</p>
              <dl>
                ${postCompetition.routes.map((route) => `
                  <div>
                    <dt>${route.size} CONTROLLED A/B</dt>
                    <dd>−${route.speedupPct.toFixed(2)}%</dd>
                    <small>${route.beforeUs.toFixed(3)} → ${route.afterUs.toFixed(3)} µs</small>
                  </div>
                `).join("")}
                <div>
                  <dt>LOCAL BEST GEOMEAN</dt>
                  <dd>${postCompetition.localBestMs.toFixed(6)} ms</dd>
                  <small>best across the retained 15 rows</small>
                </div>
              </dl>
              <p class="post-competition-boundary">The A/B tests directly establish faster targeted routes. The local best is numerically below the original ${online.score_ms.toFixed(6)} ms online score, but the harness and statistic differ; it is not a new leaderboard result.</p>
            </section>
          `
          : "";
        return `
          <section class="benchmark-suite" data-algorithm="${algorithm}">
            <header class="suite-head">
              <span class="suite-name">${algorithm}</span>
              <span class="suite-context">online competition vs checked-in evidence</span>
            </header>
            <section class="competition-snapshot" aria-label="Original GPU MODE result">
              <header>
                <div><span>ORIGINAL GPU MODE RESULT</span><strong>problem ${online.problem_id} · ${online.display_name}</strong></div>
                <a href="${online.leaderboard_url}" target="_blank" rel="noreferrer">open ranking ↗</a>
              </header>
              <dl>
                <div><dt>PLACEMENT</dt><dd>#${online.rank}</dd></div>
                <div><dt>ONLINE SCORE</dt><dd>${online.score_ms.toFixed(6)} ms</dd></div>
                <div><dt>SUBMISSION</dt><dd>${online.submission_id}</dd></div>
                <div><dt>OFFICIAL CASES</dt><dd>${online.benchmark_count}</dd></div>
              </dl>
              <p>${alignmentNote}</p>
            </section>
            ${postCompetitionCard}
            <div class="retained-measurement-head">
              <div><span>${measurementLabel}</span><small>sha256 ${ROUTES[algorithm].hash.slice(0, 12)}…</small></div>
              ${boundary}
            </div>
            <div class="suite-score">
              <strong>${geomean.toFixed(4)}</strong>
              <span>${scoreLabel}</span>
            </div>
            <p class="suite-pass">${passed}/${rows.length} retained rows pass correctness</p>
            <div class="bench-list">${bars}</div>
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
rebuildModel();
renderBenchmarks();

let mathFitFrame = 0;
window.addEventListener("resize", () => {
  cancelAnimationFrame(mathFitFrame);
  mathFitFrame = requestAnimationFrame(() => fitDisplayedMath(document.querySelector("main")));
});
