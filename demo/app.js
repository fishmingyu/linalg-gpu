const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";

const COLORS = {
  POTRF: "#f4a261",
  TRSM: "#e76f51",
  SYRK: "#2a9d8f",
  GEMM: "#4f8fe9",
  GEQRT: "#d66ec8",
  TSQRT: "#ef9b5b",
  LARFB: "#55b8a8",
  SSRFB: "#659bf1",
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
    hash: "59e27720c4a9b1a513865641a7c458e783f76aa9685df9e84250980ca9bf4560",
    summary:
      "A fused Triton/CUDA portfolio for fixed benchmark shapes: persistent kernels for small matrices, and mixed-precision causal panels with guarded routes for large matrices.",
    caveat:
      "POTRF/TRSM/SYRK/GEMM is a teaching projection. Production fuses several boundaries, so a colored tile is not necessarily one physical launch.",
    links: [
      ["artifact", "../cholesky/submission.py"],
      ["technical report", "../cholesky/reports/TECHNICAL_REPORT.md"],
      ["math", "../docs/algorithms/cholesky.md"],
    ],
  },
  qr: {
    hash: "9bc07be7ed8fb53992f6e5cda1dc72301f942973e227dcba0bbc0edfdeb0136a",
    summary:
      "A combination of shape-specialized Householder leaves, recursive panels, compact-WY/Tensor-Core trailing updates, and a guarded CholeskyQR route.",
    caveat:
      "Four PLASMA-style tile tasks explain the dependency shape. Full-matrix megakernels, graph replay, and fused production updates change physical launch boundaries.",
    links: [
      ["artifact", "../qr/submission.py"],
      ["algorithm", "../qr/ALGORITHM.md"],
      ["math", "../docs/algorithms/qr.md"],
    ],
  },
  eigh: {
    hash: "67a86e5f1b49693c1aa4acf936e171c75d42c5e9d26769952baf19233169b603",
    summary:
      "E3631 hybrid: the r1 general floor plus E3629 dense, rank-deficient, and geometric specialists, dispatched by shape and structural probes.",
    caveat:
      "Eigh is not tiled elimination. Time shares for reduction, the structured eigensolve, and back-transform require explicit phase instrumentation.",
    links: [
      ["artifact", "../eigh/submission.py"],
      ["route report", "../eigh/reports/E3631_R1_E3629_HYBRID_20260717.md"],
      ["math", "../docs/algorithms/eigh.md"],
    ],
  },
};

let trace = null;
let timer = null;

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

function renderImplementation() {
  const route = ROUTES[trace.algorithm];
  const links = route.links
    .map(([label, href]) => `<a href="${href}">${label}</a>`)
    .join("");
  $("implementation").innerHTML = `
    <p>${route.summary}</p>
    <p class="route-caveat">${route.caveat}</p>
    <div class="route-meta">
      <code>sha256 ${route.hash.slice(0, 12)}…</code>
      <nav>${links}</nav>
    </div>
  `;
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
      let color = "#263044";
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
          rx: 3,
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
        rx: 4,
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
  const unit = trace.source === "profiler" ? " μs" : " units";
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
        stroke: "#364156",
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
          rx: 3,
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
        stroke: "#68758a",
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

  const measured = trace.source === "profiler";
  $("gantt-title").textContent = measured ? "Profiler timeline" : "Model schedule";
  $("gantt-caption").textContent = measured
    ? "Imported measured events; verify artifact, environment, and case metadata"
    : "Generated scheduler output; toggle lookahead to compare idle gaps and makespan";
}

function renderEigh() {
  const modeledPhases = [
    {
      name: "Dense → band → tridiagonal",
      blas: "BLAS-2 pressure → BLAS-3",
      behavior: "two-stage reduction raises arithmetic intensity",
      color: "#e76f51",
    },
    {
      name: "Tridiagonal eigensolve",
      blas: "structured solver",
      behavior: "structured divide-and-conquer or MRRR-style solve",
      color: "#f4a261",
    },
    {
      name: "Back-transform",
      blas: "BLAS-3 friendly",
      behavior: "apply the accumulated orthogonal transformations",
      color: "#4f8fe9",
    },
  ];
  const imported = Array.isArray(trace.phases) ? trace.phases : null;
  const measured =
    trace.source === "profiler" &&
    imported?.length &&
    imported.every((phase) => Number.isFinite(phase.duration_us));
  const phases = measured ? imported : modeledPhases;
  const total = measured
    ? phases.reduce((sum, phase) => sum + phase.duration_us, 0)
    : phases.length;

  const stack = phases
    .map((phase, index) => {
      const width = measured ? (100 * phase.duration_us) / total : 100 / total;
      const color = phase.color || modeledPhases[index]?.color || "#659bf1";
      const detail = measured
        ? `${phase.duration_us.toFixed(1)} μs · ${(width).toFixed(1)}%`
        : phase.blas;
      return `<div style="width:${width}%;background:${color}"><strong>${phase.name}</strong><small>${detail}</small></div>`;
    })
    .join("");
  const notes = phases
    .map(
      (phase) =>
        `<li><strong>${phase.name}</strong><span>${phase.behavior || phase.blas_level || "phase-instrumented measurement"}</span></li>`,
    )
    .join("");

  $("phases").innerHTML = `
    <div class="phase-stack">${stack}</div>
    <ol class="phase-list">${notes}</ol>
    <p class="note">${
      measured
        ? "MEASURED — widths come from imported phase durations."
        : "MODEL — equal widths show phase order only; no timing percentage is claimed."
    }</p>
  `;
}

function renderTraceNote() {
  if (trace.source === "profiler") {
    const artifact = trace.artifact_sha256.slice(0, 12);
    $("trace-note").textContent =
      `MEASURED TRACE — ${artifact}… · ${trace.environment_id} · ` +
      `b${trace.case.batch}, n${trace.case.n}`;
    return;
  }
  if (trace.algorithm === "eigh") {
    $("trace-note").textContent =
      "MODEL — Eigh phase structure; equal widths do not imply equal time.";
    return;
  }
  const mode = $("lookahead").checked ? "lookahead on" : "serialized lane";
  $("trace-note").textContent =
    `MODEL — ${trace.tile_count}×${trace.tile_count} tile dependencies · ` +
    `${mode} · makespan ${Math.round(maxTime())} units.`;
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
  renderImplementation();
  renderTraceNote();
  renderTakeaway();

  const isEigh = trace.algorithm === "eigh";
  const hasEvents = trace.events.length > 0;
  const hasTiles = trace.events.some((item) => item.tiles.length > 0);

  $("matrix-card").classList.toggle("hidden", isEigh || !hasTiles);
  $("dag-card").classList.toggle("hidden", isEigh || !hasEvents);
  $("gantt-card").classList.toggle("hidden", !hasEvents);
  $("eigh-card").classList.toggle("hidden", !isEigh);
  $("lookahead").disabled = isEigh || trace.source === "profiler";
  $("scrubber").disabled = !hasEvents;
  $("play").disabled = !hasEvents;

  if (isEigh) renderEigh();
  if (hasTiles && !isEigh) renderMatrix();
  if (hasEvents && !isEigh) renderDag();
  if (hasEvents) renderGantt();

  const unit = trace.source === "profiler" ? "μs" : "model units";
  $("time-value").textContent = hasEvents
    ? `${Math.round(cutoff())} / ${Math.round(maxTime())} ${unit}`
    : "phase view";
  highlightBenchmark();
}

function rebuildModel() {
  trace = makeModelTrace();
  $("scrubber").value = 1;
  render();
}

function validateTrace(candidate) {
  if (!candidate || typeof candidate !== "object") {
    throw new Error("trace must be a JSON object");
  }
  if (!["model", "profiler"].includes(candidate.source)) {
    throw new Error("source must be model or profiler");
  }
  if (!["cholesky", "qr", "eigh"].includes(candidate.algorithm)) {
    throw new Error("unknown algorithm");
  }
  if (!Number.isInteger(candidate.tile_count) || candidate.tile_count < 1) {
    throw new Error("tile_count must be a positive integer");
  }
  if (!Array.isArray(candidate.events)) {
    throw new Error("missing events array");
  }
  const ids = new Set();
  for (const item of candidate.events) {
    for (const key of [
      "id",
      "kernel",
      "tiles",
      "stream",
      "start_us",
      "end_us",
      "depends_on",
    ]) {
      if (!(key in item)) throw new Error(`event is missing ${key}`);
    }
    if (ids.has(item.id)) throw new Error(`duplicate event id: ${item.id}`);
    ids.add(item.id);
    if (item.end_us < item.start_us) {
      throw new Error(`event ${item.id} ends before it starts`);
    }
  }
  if (candidate.source === "profiler") {
    if (!/^[0-9a-f]{64}$/.test(candidate.artifact_sha256 || "")) {
      throw new Error("profiler trace requires artifact_sha256");
    }
    if (!candidate.environment_id || !candidate.case) {
      throw new Error("profiler trace requires environment_id and case");
    }
  }
  return candidate;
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
$("trace-file").onchange = async (event_) => {
  const file = event_.target.files[0];
  if (!file) return;
  try {
    trace = validateTrace(JSON.parse(await file.text()));
    $("algorithm").value = trace.algorithm;
    const displayedTiles = Math.min(6, Math.max(3, trace.tile_count));
    $("tiles").value = displayedTiles;
    $("tile-value").textContent = `${trace.tile_count}×${trace.tile_count}`;
    $("scrubber").value = 1;
    render();
  } catch (error) {
    $("trace-note").textContent = `Cannot load trace: ${error.message}`;
  }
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
  return `b${row.batch} · n${row.n}`;
}

async function renderBenchmarks() {
  const target = $("benchmarks");
  const suites = [
    ["qr", "qr-public.json", false],
    ["eigh", "eigh-public.json", false],
    ["cholesky", "cholesky-public-local.json", true],
  ];
  try {
    const loaded = await Promise.all(
      suites.map(async ([algorithm, filename, local]) => {
        const response = await fetch(`../results/gb200/${filename}`);
        if (!response.ok) throw new Error(`${filename}: HTTP ${response.status}`);
        return [algorithm, await response.json(), local];
      }),
    );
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
                <i style="width:${Math.max(1, (100 * row.mean_ms) / max)}%"></i>
                <b>${row.mean_ms.toFixed(4)} ms</b>
              </div>
            `,
          )
          .join("");
        const boundary = local
          ? '<span class="evidence-tag local">local-compatible</span>'
          : '<span class="evidence-tag">evaluator-compatible</span>';
        return `
          <section class="benchmark-suite" data-algorithm="${algorithm}">
            <h3>${algorithm.toUpperCase()} · ${passed}/${rows.length} pass ${boundary}</h3>
            <p class="geomean">mean geomean ${geomean.toFixed(4)} ms</p>
            ${bars}
          </section>
        `;
      })
      .join("");
    highlightBenchmark();
  } catch (error) {
    target.innerHTML = `
      <p class="note">Cannot load measured results: ${error.message}. Serve from the repository root with <code>make serve</code>.</p>
    `;
  }
}

rebuildModel();
renderBenchmarks();
