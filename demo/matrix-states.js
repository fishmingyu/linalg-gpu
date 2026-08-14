(() => {
  "use strict";

  const N = 6;
  const DOT = "·";

  const clone = (matrix) => matrix.map((row) => row.slice());
  const zeros = (rows = N, columns = N, fill = 0) =>
    Array.from({ length: rows }, () => Array(columns).fill(fill));
  const identity = (size = N) => {
    const result = zeros(size, size);
    for (let index = 0; index < size; index += 1) result[index][index] = 1;
    return result;
  };
  const transpose = (matrix) =>
    Array.from({ length: matrix[0].length }, (_, column) =>
      Array.from({ length: matrix.length }, (_, row) => matrix[row][column]));
  const multiply = (left, right) => {
    const result = zeros(left.length, right[0].length);
    for (let row = 0; row < left.length; row += 1) {
      for (let column = 0; column < right[0].length; column += 1) {
        let value = 0;
        for (let inner = 0; inner < right.length; inner += 1) {
          value += left[row][inner] * right[inner][column];
        }
        result[row][column] = value;
      }
    }
    return result;
  };
  const add = (left, right) =>
    left.map((row, i) => row.map((value, j) => value + right[i][j]));
  const subtract = (left, right) =>
    left.map((row, i) => row.map((value, j) => value - right[i][j]));
  const scale = (matrix, factor) => matrix.map((row) => row.map((value) => value * factor));
  const outer = (left, right) => left.map((x) => right.map((y) => x * y));
  const dot = (left, right) => left.reduce((sum, value, index) => sum + value * right[index], 0);
  const norm = (vector) => Math.sqrt(dot(vector, vector));
  const diagonal = (values) => {
    const result = zeros(values.length, values.length);
    values.forEach((value, index) => { result[index][index] = value; });
    return result;
  };
  const block = (matrix, rowStart, rowEnd, columnStart, columnEnd) =>
    matrix.slice(rowStart, rowEnd).map((row) => row.slice(columnStart, columnEnd));
  const setBlock = (target, source, rowStart = 0, columnStart = 0) => {
    source.forEach((row, i) => row.forEach((value, j) => {
      if (rowStart + i < target.length && columnStart + j < target[0].length) {
        target[rowStart + i][columnStart + j] = value;
      }
    }));
    return target;
  };
  const pad = (matrix, rowStart = 0, columnStart = 0, fill = DOT) =>
    setBlock(zeros(N, N, fill), matrix, rowStart, columnStart);
  const vectorColumn = (vector, column = 0) => {
    const result = zeros(N, N, DOT);
    vector.slice(0, N).forEach((value, row) => { result[row][column] = value; });
    return result;
  };
  const clean = (matrix, epsilon = 1e-10) =>
    matrix.map((row) => row.map((value) => Math.abs(value) < epsilon ? 0 : value));

  function format(value) {
    if (typeof value === "string") return value;
    if (!Number.isFinite(value)) return "?";
    if (Math.abs(value) < 0.0005) return "0";
    if (Math.abs(value - Math.round(value)) < 0.0005 && Math.abs(value) < 100) {
      return String(Math.round(value)).replace("-", "−");
    }
    const digits = Math.abs(value) >= 10 ? 1 : 2;
    let rendered = value.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");
    rendered = rendered.replace(/^(-?)0\./, "$1.").replace("-", "−");
    return rendered;
  }

  function state(tex, fallback, detail, values, options = {}) {
    return {
      tex,
      fallback,
      detail,
      values,
      badge: options.badge || "ROUNDED SNAPSHOT",
      kind: options.kind || "numeric",
      region: options.region,
      descriptor: options.descriptor,
    };
  }

  function cholesky(matrix) {
    const size = matrix.length;
    const factor = zeros(size, size);
    for (let column = 0; column < size; column += 1) {
      let diagonalValue = matrix[column][column];
      for (let k = 0; k < column; k += 1) diagonalValue -= factor[column][k] ** 2;
      factor[column][column] = Math.sqrt(Math.max(diagonalValue, 0));
      for (let row = column + 1; row < size; row += 1) {
        let value = matrix[row][column];
        for (let k = 0; k < column; k += 1) value -= factor[row][k] * factor[column][k];
        factor[row][column] = value / factor[column][column];
      }
    }
    return factor;
  }

  function lowerColumnState(factor, pivot, phase) {
    const result = zeros(N, N, DOT);
    for (let row = 0; row < N; row += 1) {
      for (let column = 0; column < Math.min(row + 1, pivot); column += 1) {
        result[row][column] = factor[row][column];
      }
    }
    result[pivot][pivot] = phase === "unknown" ? "?" : factor[pivot][pivot];
    if (phase === "column") {
      for (let row = pivot + 1; row < N; row += 1) result[row][pivot] = factor[row][pivot];
    }
    return result;
  }

  function lowerOnly(matrix) {
    return matrix.map((row, i) => row.map((value, j) => j <= i ? value : DOT));
  }

  function blockCholeskyWorkspace(A, L, phase) {
    const result = zeros(N, N, DOT);
    const L00 = block(L, 0, 2, 0, 2);
    const L10 = block(L, 2, N, 0, 2);
    const A10 = block(A, 2, N, 0, 2);
    const A11 = block(A, 2, N, 2, N);
    const schur = subtract(A11, multiply(L10, transpose(L10)));
    setBlock(result, lowerOnly(L00), 0, 0);
    setBlock(result, phase >= 2 ? L10 : A10, 2, 0);
    setBlock(result, phase >= 3 ? lowerOnly(schur) : lowerOnly(A11), 2, 2);
    return result;
  }

  function tileCholeskyState(step) {
    const result = zeros(N, N, DOT);
    const pivot = 2;
    for (let row = 0; row < N; row += 1) {
      for (let column = 0; column <= row; column += 1) {
        if (column < pivot) result[row][column] = "✓";
        else result[row][column] = "A";
      }
    }
    result[pivot][pivot] = step === 0 ? "P" : "✓";
    if (step >= 1) {
      for (let row = pivot + 1; row < N; row += 1) result[row][pivot] = "T";
    }
    if (step >= 2) {
      for (let index = pivot + 1; index < N; index += 1) result[index][index] = "S";
    }
    if (step >= 3) {
      for (let row = pivot + 1; row < N; row += 1) {
        for (let column = pivot + 1; column < row; column += 1) result[row][column] = "G";
      }
    }
    return result;
  }

  function buildCholeskyStates() {
    const L = [
      [3, 0, 0, 0, 0, 0],
      [1, 3, 0, 0, 0, 0],
      [1, 1, 3, 0, 0, 0],
      [0, 1, 1, 3, 0, 0],
      [1, 0, 1, 1, 3, 0],
      [1, 1, 0, 1, 1, 3],
    ];
    const A = multiply(L, transpose(L));
    const L00 = block(L, 0, 2, 0, 2);
    const L10 = block(L, 2, N, 0, 2);
    const A10 = block(A, 2, N, 0, 2);
    const A11 = block(A, 2, N, 2, N);
    const schur = subtract(A11, multiply(L10, transpose(L10)));
    const inverseL00 = [[1 / 3, 0], [-1 / 9, 1 / 3]];

    const panelEquation = zeros(N, N, DOT);
    setBlock(panelEquation, lowerOnly(L00), 0, 0);
    setBlock(panelEquation, A10, 2, 0);
    const inverseView = pad(inverseL00, 0, 0);
    const solvedPanel = pad(L10, 2, 0);
    const schurView = pad(schur, 2, 2);

    const perturbed = L.map((row, i) => row.map((value, j) => {
      if (j > i || value === 0) return 0;
      const delta = i === j ? (i % 2 === 0 ? -0.06 : 0.05) : ((i + j) % 2 ? 0.03 : -0.025);
      return value + delta;
    }));
    const residual = subtract(A, multiply(perturbed, transpose(perturbed)));
    const correction = subtract(L, perturbed);
    const refined = add(perturbed, correction);

    const quantized = L.map((row, i) => row.map((value, j) => {
      if (j > i || value === 0) return 0;
      return value * (1 + (((i * 3 + j) % 3) - 1) * 0.018);
    }));
    const quantizedError = subtract(A, multiply(quantized, transpose(quantized)));
    const qL10 = block(quantized, 2, N, 0, 2);
    const quantizedSchur = subtract(A11, multiply(qL10, transpose(qL10)));

    return [
      [
        state("A", "A", "input SPD matrix; a₄₂ = 4 is highlighted", A, { region: "entry" }),
        state("L_{:,0:1}", "L[:,0:1]", "columns 0 and 1 are known; ℓ₂₂ is still unknown and column 2 has not been written", lowerColumnState(L, 2, "unknown"), { region: "row-history" }),
        state("(L_{:,0:1},§ell_{22})", "(L[:,0:1], l22)", "the positive pivot ℓ₂₂ = 3 has just been committed; entries below it remain unwritten", lowerColumnState(L, 2, "pivot"), { region: "pivot" }),
        state("L_{:,0:2}", "L[:,0:2]", "column 2 is now complete: (ℓ₃₂,ℓ₄₂,ℓ₅₂) = (1,1,0)", lowerColumnState(L, 2, "column"), { region: "column" }),
      ],
      [
        state("A=§begin{bmatrix}A_{00}&A_{10}^{§mathsf T}§§A_{10}&A_{11}§end{bmatrix}", "A partition", "2+4 block partition of the same worked SPD matrix", A, { region: "partition" }),
        state("§operatorname{potrf}(A_{00})§to L_{00}", "POTRF(A00) → L00", "lower storage now contains L₀₀; A₁₀ and A₁₁ are unchanged", blockCholeskyWorkspace(A, L, 1), { region: "block00" }),
        state("A_{10}L_{00}^{-§mathsf T}=L_{10}", "A10 L00^-T = L10", "TRSM replaces the block-column RHS by the solved L₁₀", blockCholeskyWorkspace(A, L, 2), { region: "block10" }),
        state("S=A_{11}-L_{10}L_{10}^{§mathsf T}", "S = A11 − L10 L10ᵀ", "the lower-right block is numerically updated to the Schur complement", blockCholeskyWorkspace(A, L, 3), { region: "trailing" }),
      ],
      [0, 1, 2, 3].map((step) => state(
        `§mathcal T^{(${step})}`,
        `tile state ${step}`,
        [
          "P marks the current POTRF tile; each cell represents one b × b tile",
          "T marks TRSM-complete tiles released below the pivot",
          "S marks diagonal SYRK updates in the trailing frontier",
          "G marks off-diagonal GEMM updates; ✓ is already factored",
        ][step],
        tileCholeskyState(step),
        { region: ["tile-pivot", "tile-column", "diag", "trailing"][step], kind: "tile", badge: "SYMBOLIC TILE STATE" },
      )),
      [
        state("(L_{00},A_{10})", "(L00, A10)", "known triangular block and the unsolved panel RHS", panelEquation, { region: "block10" }),
        state("U=L_{00}^{-1}", "U = L00^-1", "the 2×2 inverse is formed once and remains on chip", inverseView, { region: "block00" }),
        state("L_{10}=A_{10}U^{§mathsf T}", "L10 = A10 Uᵀ", "the panel values after the inverse-GEMM transformation", solvedPanel, { region: "block10" }),
        state("S=A_{11}-L_{10}L_{10}^{§mathsf T}", "updated S", "the same numerical Schur complement as the direct TRSM route", schurView, { region: "trailing" }),
      ],
      [
        state("R^{(0)}=A-L^{(0)}L^{(0)§mathsf T}", "R(0)", "residual produced by a deliberately perturbed lower factor", residual, { region: "full" }),
        state("§mathrm dL=L-L^{(0)}", "dL", "lower-triangular correction target; upper entries are structurally absent", lowerOnly(correction), { region: "lower" }),
        state("§Delta L", "ΔL", "the same correction field; the current entry (i,j) = (4,2) is +0.025", lowerOnly(correction), { region: "entry" }),
        state("L^{(1)}=L^{(0)}+§mathrm dL", "L(1)", "accepted correction restores the worked factor before recertification", lowerOnly(refined), { region: "lower" }),
      ],
      [
        state("§mathcal Q(L)", "Q(L)", "simulated low-precision panel history; small deterministic quantization error is visible", lowerOnly(quantized), { region: "history" }),
        state("S^{(p)}", "S(p)", "trailing matrix after subtracting the quantized first block-column", pad(quantizedSchur, 2, 2), { region: "trailing" }),
        state("E^{(p)}=A-§mathcal Q(L)§mathcal Q(L)^{§mathsf T}", "E(p)", "global reconstruction error induced by that quantized history", quantizedError, { region: "full" }),
        state("L", "certified L", "high-precision repair returns the candidate to the contract", lowerOnly(L), { region: "lower" }),
      ],
    ];
  }

  function householderQR(matrix) {
    const rows = matrix.length;
    const columns = matrix[0].length;
    const R = clone(matrix);
    let Q = identity(rows);
    const reflectors = [];
    const steps = [];
    for (let k = 0; k < Math.min(rows, columns); k += 1) {
      const x = Array.from({ length: rows - k }, (_, index) => R[k + index][k]);
      const xNorm = norm(x);
      if (xNorm < 1e-12) continue;
      const alpha = x[0] >= 0 ? -xNorm : xNorm;
      const raw = x.slice();
      raw[0] -= alpha;
      const first = raw[0];
      const u = raw.map((value) => value / first);
      const tau = 2 / dot(u, u);
      for (let column = k; column < columns; column += 1) {
        let projection = 0;
        for (let index = 0; index < u.length; index += 1) projection += u[index] * R[k + index][column];
        projection *= tau;
        for (let index = 0; index < u.length; index += 1) R[k + index][column] -= u[index] * projection;
      }
      for (let row = k + 1; row < rows; row += 1) R[row][k] = 0;
      R[k][k] = alpha;
      const H = identity(rows);
      for (let i = 0; i < u.length; i += 1) {
        for (let j = 0; j < u.length; j += 1) H[k + i][k + j] -= tau * u[i] * u[j];
      }
      Q = multiply(Q, H);
      reflectors.push({ k, raw, u, tau, alpha, H });
      steps.push(clean(clone(R)));
    }
    const packed = clone(R);
    reflectors.forEach(({ k, u }) => {
      for (let row = k + 1; row < rows; row += 1) packed[row][k] = u[row - k];
    });
    return { Q: clean(Q), R: clean(R), packed: clean(packed), reflectors, steps };
  }

  function compactWY(reflectors, size) {
    const width = reflectors.length;
    const V = zeros(size, width);
    reflectors.forEach(({ k, u }, column) => {
      u.forEach((value, index) => { V[k + index][column] = value; });
    });
    const T = zeros(width, width);
    reflectors.forEach(({ tau }, column) => {
      T[column][column] = tau;
      if (column === 0) return;
      const w = Array(column).fill(0);
      for (let previous = 0; previous < column; previous += 1) {
        let inner = 0;
        for (let row = 0; row < size; row += 1) inner += V[row][previous] * V[row][column];
        w[previous] = -tau * inner;
      }
      for (let row = 0; row < column; row += 1) {
        let value = 0;
        for (let inner = 0; inner < column; inner += 1) value += T[row][inner] * w[inner];
        T[row][column] = value;
      }
    });
    return { V, T };
  }

  function tileQRState(step) {
    const result = zeros(N, N, "A");
    const pivot = 2;
    for (let index = 0; index < pivot; index += 1) {
      result[index][index] = "✓";
      for (let row = index + 1; row < N; row += 1) result[row][index] = "0";
    }
    result[pivot][pivot] = step === 0 ? "G" : "✓";
    if (step >= 1) for (let column = pivot + 1; column < N; column += 1) result[pivot][column] = "F";
    if (step >= 2) for (let row = pivot + 1; row < N; row += 1) result[row][pivot] = "T";
    if (step >= 3) {
      for (let row = pivot + 1; row < N; row += 1) {
        for (let column = pivot + 1; column < N; column += 1) result[row][column] = "S";
      }
    }
    return result;
  }

  function solveRightUpper(matrix, upper) {
    return matrix.map((source) => {
      const solution = Array(upper.length).fill(0);
      for (let column = 0; column < upper.length; column += 1) {
        let value = source[column];
        for (let previous = 0; previous < column; previous += 1) {
          value -= solution[previous] * upper[previous][column];
        }
        solution[column] = value / upper[column][column];
      }
      return solution;
    });
  }

  function buildQRStates() {
    const A = [
      [4, 1, -2, 2, 1, 0],
      [1, 2, 0, 1, -1, 2],
      [-2, 0, 3, -2, 2, 1],
      [2, 1, -2, -1, 3, 0],
      [1, -1, 2, 3, 2, 1],
      [0, 2, 1, 0, 1, 4],
    ];
    const qr = householderQR(A);
    const first = qr.reflectors[0];
    const rawChord = vectorColumn(first.raw);
    const normalizedVector = vectorColumn(first.u);
    const transformed = vectorColumn([first.alpha, 0, 0, 0, 0, 0]);
    const { V, T } = compactWY(qr.reflectors.slice(0, 2), N);
    const C = A.map((row) => row.slice(2));
    const W = multiply(transpose(V), C);
    const coupledW = multiply(transpose(T), W);
    const updatedC = subtract(C, multiply(V, coupledW));
    const gramV = multiply(transpose(V), V);
    const VT = zeros(N, N, DOT);
    setBlock(VT, V, 0, 0);
    setBlock(VT, T, 0, 4);

    const G = multiply(transpose(A), A);
    const cholG = cholesky(G);
    const choleskyR = transpose(cholG);
    const choleskyQ = solveRightUpper(A, choleskyR);
    const correlation = G.map((row, i) => row.map((value, j) => value / Math.sqrt(G[i][i] * G[j][j])));
    const n4096GuardDescriptor = [
      ["source shape", "2×4096×4096"],
      ["samples", "64 positions · 6 loads each"],
      ["scale ratio", "1e−3 … 0.3"],
      ["|correlation|", "< 0.95"],
      ["row ratio", "≥ 1e−3"],
      ["far signal", "> 0"],
    ];

    return [
      [
        state("u=x-§beta e_1", "raw chord u", `u₁ = ${first.raw[0].toFixed(5)} for β = ${first.alpha.toFixed(5)}; this is not the packed normal`, rawChord, { region: "tail" }),
        state("v=u/u_1", "normalized v", "the source-compatible packed convention has v₁=1 and stores only the tail", normalizedVector, { region: "tail" }),
        state("(v,§tau)", "normalized (v, τ)", `τ = ${first.tau.toFixed(5)} after rescaling u into v`, normalizedVector, { region: "tail" }),
        state("H_0x=§beta e_1", "H0x = βe1", "the active column changes numerically to one nonzero followed by zeros", transformed, { region: "zero-column" }),
      ],
      [
        state("A^{(0)}", "A(0)", "input working matrix before any reflector", A, { region: "full" }),
        state("A^{(1)}=H_0A^{(0)}", "A(1) = H0 A(0)", "after reflector 0: column 0 is triangularized and all trailing columns changed", qr.steps[0], { region: "upper-progress" }),
        state("R=H_5§cdots H_0A", "final R", "after the complete reflector chain; subdiagonal values are numerical zeros", qr.R, { region: "upper" }),
        state("§widehat A=(R,§{v_j§})", "packed (R, vj)", "R occupies the upper triangle; normalized reflector tails occupy the strict lower triangle", qr.packed, { region: "packed" }),
      ],
      [
        state("[V§mid T]", "[V | T]", "first two reflector columns in V; the 2×2 T block is placed at top right", VT, { region: "panel-vt" }),
        state("T_j", "new T column", "the 2×2 upper T generated by the exact compact-WY recurrence", pad(T), { region: "small-block" }),
        state("T^{§mathsf T}(V^{§mathsf T}C)", "Tᵀ(VᵀC)", "the 2×4 projected workspace after applying the ordered small coupling", pad(coupledW), { region: "rect-top" }),
        state("C§leftarrow C-VW", "updated C", "the 6×4 trailing block after applying Qₚᵀ in compact-WY form", pad(updatedC), { region: "rect-left" }),
      ],
      [
        state("Q_0=H_0", "Q0 = H0", "minimal b₀=b₁=1 worked composition; production evidence below uses 96+96 leaves", qr.reflectors[0].H, { region: "full" }),
        state("Q_1=H_1", "Q1 = H1", "second embedded reflector; its leading row and column remain identity", qr.reflectors[1].H, { region: "full" }),
        state("V=[V_0§;V_1]", "stacked V", "two normalized reflector columns stored side by side", pad(V), { region: "wy-panel" }),
        state("T", "T", "2×2 upper-triangular coupling matrix generated by DLARFT-style recurrence", pad(T), { region: "small-block" }),
      ],
      [
        state("[V§mid T_{§mathrm{math}}]", "[V | Tmath]", "worked WY factors; production H, τ, V32, and V16 are separate buffers", VT, { region: "wy-panel" }),
        state("G=V^{§mathsf T}V", "G = VᵀV", "worked Gram only; production builds Tapply in a separate subsequent boundary", pad(gramV), { region: "gram" }),
        state("C§leftarrow C-VW", "far update", "worked trailing block after project, couple, and lift", pad(updatedC), { region: "rect-left" }),
        state("§widehat A", "packed H", "upper triangle stores R and strict lower triangle stores reflector tails; τ is a separate vector, not shown", qr.packed, { region: "packed" }),
      ],
      [
        state("g_{§mathrm{sample}}(A)", "sampled pre-guard", "source-backed n=4096 gate descriptor; this is not a state of the worked 6×6 matrix", null, { kind: "descriptor", badge: "SOURCE-BACKED GATE", descriptor: n4096GuardDescriptor }),
        state("G=X^{§mathsf T}X", "G = XᵀX", "worked Gram matrix; κ(G)=κ(X)² explains the risk, but the source gate does not estimate κ", G, { region: "full" }),
        state("R=§operatorname{chol}(G)^{§mathsf T}", "R = chol(G)ᵀ", "upper-triangular Cholesky factor of the worked Gram matrix", choleskyR, { region: "upper" }),
        state("Q_p=XR^{-1}", "internal Qp", "worked CholeskyQR panel basis; this is not the returned compact representation", choleskyQ, { region: "full" }),
        state("§widehat A", "packed H", "worked compact QR storage after signed reconstruction; τ is a separate vector, while V and T are internal route data", qr.packed, { region: "packed" }),
      ],
    ];
  }

  function dctEigensystem() {
    const Q = zeros(N, N);
    for (let row = 0; row < N; row += 1) {
      for (let column = 0; column < N; column += 1) {
        Q[row][column] = column === 0
          ? Math.sqrt(1 / N)
          : Math.sqrt(2 / N) * Math.cos(Math.PI * (2 * row + 1) * column / (2 * N));
      }
    }
    const values = [1, 2, 4, 7, 11, 16];
    const A = multiply(multiply(Q, diagonal(values)), transpose(Q));
    return { A, Q, values };
  }

  function jacobiEigen(matrix) {
    const size = matrix.length;
    const A = clone(matrix);
    let vectors = identity(size);
    for (let iteration = 0; iteration < 120; iteration += 1) {
      let p = 0;
      let q = 1;
      let largest = 0;
      for (let row = 0; row < size; row += 1) {
        for (let column = row + 1; column < size; column += 1) {
          if (Math.abs(A[row][column]) > largest) {
            largest = Math.abs(A[row][column]);
            p = row;
            q = column;
          }
        }
      }
      if (largest < 1e-12) break;
      const angle = 0.5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]);
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      for (let index = 0; index < size; index += 1) {
        if (index === p || index === q) continue;
        const aip = A[index][p];
        const aiq = A[index][q];
        A[index][p] = A[p][index] = cosine * aip - sine * aiq;
        A[index][q] = A[q][index] = sine * aip + cosine * aiq;
      }
      const app = A[p][p];
      const aqq = A[q][q];
      const apq = A[p][q];
      A[p][p] = cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq;
      A[q][q] = sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq;
      A[p][q] = A[q][p] = 0;
      for (let row = 0; row < size; row += 1) {
        const vip = vectors[row][p];
        const viq = vectors[row][q];
        vectors[row][p] = cosine * vip - sine * viq;
        vectors[row][q] = sine * vip + cosine * viq;
      }
    }
    const order = Array.from({ length: size }, (_, index) => index)
      .sort((left, right) => A[left][left] - A[right][right]);
    return {
      values: order.map((index) => A[index][index]),
      vectors: vectors.map((row) => order.map((index) => row[index])),
    };
  }

  function tridiagonalize(matrix) {
    let T = clone(matrix);
    let Q = identity(matrix.length);
    const vectors = [];
    const steps = [];
    for (let k = 0; k < matrix.length - 2; k += 1) {
      const x = Array.from({ length: matrix.length - k - 1 }, (_, index) => T[k + 1 + index][k]);
      const xNorm = norm(x);
      if (xNorm < 1e-12) continue;
      const alpha = x[0] >= 0 ? -xNorm : xNorm;
      const raw = x.slice();
      raw[0] -= alpha;
      const rawNorm = norm(raw);
      const unit = raw.map((value) => value / rawNorm);
      const H = identity(matrix.length);
      for (let i = 0; i < unit.length; i += 1) {
        for (let j = 0; j < unit.length; j += 1) H[k + 1 + i][k + 1 + j] -= 2 * unit[i] * unit[j];
      }
      T = multiply(multiply(H, T), H);
      T = T.map((row, i) => row.map((value, j) => (value + T[j][i]) / 2));
      for (let row = k + 2; row < matrix.length; row += 1) {
        T[row][k] = 0;
        T[k][row] = 0;
      }
      Q = multiply(Q, H);
      const embedded = Array(matrix.length).fill(0);
      unit.forEach((value, index) => { embedded[k + 1 + index] = value; });
      vectors.push(embedded);
      steps.push(clean(clone(T)));
    }
    return { T: clean(T), Q: clean(Q), vectors, steps };
  }

  function blockDiagonal(left, right) {
    const result = zeros(left.length + right.length, left.length + right.length);
    setBlock(result, left, 0, 0);
    setBlock(result, right, left.length, left.length);
    return result;
  }

  function buildEighStates() {
    const eigen = dctEigensystem();
    const A = eigen.A;
    const Q = eigen.Q;
    const Lambda = diagonal(eigen.values);
    const gram = multiply(transpose(Q), Q);
    const residual = subtract(multiply(A, Q), multiply(Q, Lambda));
    const tri = tridiagonalize(A);

    const split = 3;
    const beta = tri.T[split - 1][split];
    const rho = Math.abs(beta);
    const sign = beta >= 0 ? 1 : -1;
    const T1 = block(tri.T, 0, split, 0, split);
    const T2 = block(tri.T, split, N, split, N);
    T1[split - 1][split - 1] -= rho;
    T2[0][0] -= rho;
    const child1 = jacobiEigen(T1);
    const child2 = jacobiEigen(T2);
    const childQ = blockDiagonal(child1.vectors, child2.vectors);
    const Dvalues = [...child1.values, ...child2.values];
    const D = diagonal(Dvalues);
    const cutVector = [0, 0, 1, sign, 0, 0];
    const z = multiply(transpose(childQ), cutVector.map((value) => [value])).map((row) => row[0]);
    const merge = add(D, scale(outer(z, z), rho));
    const mergeEigen = jacobiEigen(merge);
    const selectedLambda = mergeEigen.values[2];
    const rawQ = z.map((value, index) => value / (Dvalues[index] - selectedLambda));
    const rawQNorm = norm(rawQ);
    const normalizedQ = rawQ.map((value) => value / rawQNorm);
    const secularTerms = z.map((value, index) => value * value / (Dvalues[index] - selectedLambda));

    const eigT = jacobiEigen(tri.T);
    const backQ = multiply(tri.Q, eigT.vectors);
    const backGram = multiply(transpose(backQ), backQ);
    const backResidual = subtract(multiply(A, backQ), multiply(backQ, diagonal(eigT.values)));

    const splitDisplay = clone(tri.T);
    const childDisplay = blockDiagonal(T1, T2);
    const spectrumDisplay = diagonal(eigen.values);
    const firstVector = vectorColumn(tri.vectors[0]);

    const rowSummaryDescriptor = [
      ["owner", "one row i"],
      ["energy eᵢ", "Σⱼ aᵢⱼ²"],
      ["diagonal dᵢ", "aᵢᵢ"],
      ["L1 sum sᵢ", "Σⱼ |aᵢⱼ|"],
      ["source tile", "16×512 rows"],
      ["output", "3 arrays"],
    ];
    const bitmaskDescriptor = [
      ["scope", "whole batch"],
      ["trace", "Σᵢ dᵢ"],
      ["F²", "Σᵢ eᵢ"],
      ["energy range", "min/max eᵢ"],
      ["samples", "4 off-diagonal"],
      ["output", "int32 bitmask"],
    ];
    const dispatchDescriptor = [
      ["sync", "flags.item()"],
      ["bit 0", "four direct probes are zero"],
      ["bit 2", "dense"],
      ["bit 3", "rank-deficient"],
      ["bits 5+6", "bit1 clear; may decline"],
      ["otherwise", "general path"],
    ];
    const publicContractDescriptor = [
      ["finite", "pass"],
      ["sorted", "pass"],
      ["residual", "≈0"],
      ["orth", "≈0"],
      ["internal gate", "route-specific"],
      ["authority", "public checker"],
    ];

    return [
      [
        state("A=Q§Lambda Q^{§mathsf T}", "A = QΛQᵀ", "dense symmetric input generated from the displayed DCT eigenbasis", A, { region: "symmetric" }),
        state("Q", "Q", "all six DCT eigenvector columns; values change from A to the eigenbasis", Q, { region: "eigenvectors" }),
        state("Q^{§mathsf T}Q", "QᵀQ", "numerically computed Gram matrix; off-diagonal entries round to zero", gram, { region: "gram" }),
        state("AQ-Q§Lambda", "AQ − QΛ", "computed spectral residual for the same A, Q, and Λ", residual, { region: "full" }),
      ],
      [
        state("v_0", "v0", "first Householder vector embedded below row 0", firstVector, { region: "tail" }),
        state("A^{(1)}=H_0AH_0^{§mathsf T}", "A(1) = H0 A H0ᵀ", "first two-sided similarity update; the first column is already tridiagonal", tri.steps[0], { region: "dense" }),
        state("§operatorname{spec}(A)=§operatorname{diag}(§Lambda)", "spectrum(A)", "the invariant eigenvalues are displayed on the diagonal", spectrumDisplay, { region: "spectrum" }),
        state("T=Q_H^{§mathsf T}AQ_H", "final T", "fully reduced tridiagonal matrix; entries outside the first band are numerical zeros", tri.T, { region: "band" }),
      ],
      [
        state("T", "T with cut edge", `split at β = ${format(beta)} between rows 2 and 3`, splitDisplay, { region: "split-edge" }),
        state("T_1'§oplus T_2'", "child blocks", "two corrected 3×3 child matrices before their independent eigensolves", childDisplay, { region: "split" }),
        state("D=§operatorname{diag}(D_1,D_2)", "D", "concatenated eigenvalues after the two independent 3×3 child eigensolves", D, { region: "spectrum" }),
        state("D+§rho zz^{§mathsf T}", "D + ρzzᵀ", `rank-one merge matrix with ρ = ${format(rho)}`, merge, { region: "diagonal-rank1" }),
      ],
      [
        state("D+§rho zz^{§mathsf T}", "merge matrix", "same numerical merge state carried from the previous chapter", merge, { region: "diagonal-rank1" }),
        state("D-§lambda I", "D − λI", `diagonal shift at the worked root λ = ${format(selectedLambda)}`, diagonal(Dvalues.map((value) => value - selectedLambda)), { region: "spectrum" }),
        state("q_i=§frac{z_i}{d_i-§lambda}", "raw q", "unnormalized Cauchy-form eigenvector stored as one column", vectorColumn(rawQ), { region: "vector" }),
        state("§left[§frac{z_i^2}{d_i-§lambda}§right]_i", "secular terms", `terms sum to ${format(secularTerms.reduce((sum, value) => sum + value, 0))}; −1/ρ = ${format(-1 / rho)}`, vectorColumn(secularTerms), { region: "vector" }),
        state("q/§lVert q§rVert_2", "normalized q", "the same root vector after normalization", vectorColumn(normalizedQ), { region: "vector" }),
      ],
      [
        state("S", "S", "eigenvectors of the tridiagonal T from the structured solver", eigT.vectors, { region: "eigenvectors" }),
        state("Q_HS", "QH S", "dense eigenvectors after replaying the accumulated Householder basis", backQ, { region: "eigenvectors" }),
        state("Q", "final Q", "final eigenvector matrix written to the output layout", backQ, { region: "eigenvectors" }),
        state("Q^{§mathsf T}Q", "QᵀQ", "orthogonality matrix consumed by the repair guard", backGram, { region: "gram" }),
        state("AQ-Q§Lambda", "final residual", "spectral residual after back-transform; all entries round to zero", backResidual, { region: "full" }),
      ],
      [
        state("(e_i,d_i,s_i)", "row summaries", "source-backed n=512 ownership descriptor; values shown here are definitions, not captured runtime data", null, { kind: "descriptor", badge: "SOURCE-BACKED PROBE", descriptor: rowSummaryDescriptor }),
        state("§phi", "batch bitmask", "the production n=512 flag reducer emits one batch-wide scalar, not one route per matrix", null, { kind: "descriptor", badge: "SOURCE-BACKED GATE", descriptor: bitmaskDescriptor }),
        state("§operatorname{dispatch}(§phi)", "ordered dispatch", "Python consumes the host-visible bitmask; a guarded attempt may decline and fall through to the general path", null, { kind: "descriptor", badge: "SOURCE-BACKED ROUTE", descriptor: dispatchDescriptor }),
        state("AQ-Q§Lambda", "public contract", "worked 6×6 residual and orthogonality are shown; production internal checks differ by route", null, { kind: "descriptor", badge: "WORKED RESULT", descriptor: publicContractDescriptor }),
      ],
    ];
  }

  const states = {
    cholesky: buildCholeskyStates(),
    qr: buildQRStates(),
    eigh: buildEighStates(),
  };

  window.MatrixWorkedStates = {
    get(algorithm, chapterIndex, stepIndex) {
      return states[algorithm]?.[chapterIndex]?.[stepIndex] || null;
    },
    format,
  };
})();
