const $ = (id) => document.getElementById(id);

// Separate projections keep both factors visible, including their zero regions.
function renderFactorArt(algorithm) {
  const svg = $("factor-art");
  const n = 6;
  const dense = () => true;
  const upper = (i, j) => i <= j;
  const layers = {
    cholesky: [
      ["L", "Lower triangular", (i, j) => i >= j],
      ["Lᵀ", "Upper triangular", upper],
    ],
    qr: [
      ["Q", "Orthogonal", dense],
      ["R", "Upper triangular", upper],
    ],
    eigh: [
      ["Λ", "Eigenvalues", (i, j) => i === j],
      ["Q", "Eigenvectors", dense],
    ],
  }[algorithm];
  const [first, second] = layers;
  svg.setAttribute("aria-label", layers.map(([id, label]) => id + ", " + label.toLowerCase()).join(". ")
    + ". Raised tiles can be nonzero. The empty grid denotes zeros. Blue marks the diagonal of structured factors.");
  // Parallel projections share the same axes and scale. A flat grid is visible
  // only in the zero region. Each raised tile has a top and two visible edges.
  const point = (i, j) => [39 * j - 26 * i, 24 * i + 14 * j];
  const grid = [];
  for (let k = 0; k <= n; k++) {
    grid.push(`M${point(k, 0)}L${point(k, n)}M${point(0, k)}L${point(n, k)}`);
  }
  // Group coplanar faces into paths. This avoids painting hidden faces or
  // doubling the outlines of adjacent tiles on high-density displays.
  function plane([id, label, filled], origin, caption, anchor) {
    const base = { front: "", side: "", top: "" };
    const diagonal = { front: "", side: "", top: "" };
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (!filled(i, j)) continue;
        const faces = i === j && filled !== dense ? diagonal : base;
        if (i === n - 1 || !filled(i + 1, j)) {
          faces.front += `M${point(i + 1, j)}l39 14v16l-39 -14Z`;
        }
        if (j === n - 1 || !filled(i, j + 1)) {
          faces.side += `M${point(i, j + 1)}l-26 24v16l26 -24Z`;
        }
        faces.top += `M${point(i, j)}l39 14l-26 24l-39 -14Z`;
      }
    }
    const paths = ["front", "side", "top"].map((face) => `
      <path class="factor-tile" d="${base[face]}" fill="var(--${face})"/>
      <path class="diagonal-tile" d="${diagonal[face]}" fill="var(--${face})"/>`).join("");
    return `
      <g transform="translate(${origin})">
        <path class="factor-grid" d="${grid.join("")}" transform="translate(0 16)"/>
        ${paths}
      </g>
      <g class="factor-annotation" transform="translate(${caption})" text-anchor="${anchor}">
        <text>${id}</text>
        <text y="44">${label.toUpperCase()}</text>
      </g>`;
  }
  svg.innerHTML = `
    ${plane(first, [175, 14], [615, 91], "end")}
    ${plane(second, [384, 207], [24, 352], "start")}
    <g class="factor-leader">
      <path d="M614 104H450l-31 12M26 365H189l31-12"/>
      <path d="M415 116h8m-4 -4v8M216 353h8m-4 -4v8"/>
    </g>`;
}

const covers = {
  cholesky: {
    board: 776, rank: 1,
    title: "Cholesky<br>factorization",
    subtitle: "Split a symmetric positive-definite matrix into two triangular factors. See how each pivot opens up parallel work on the GPU.",
    equation: "A = LL<sup>T</sup>",
  },
  qr: {
    board: 774, rank: 4,
    title: "Householder<br>QR",
    subtitle: "Factor a matrix into an orthogonal matrix and an upper triangular one. See how a GPU applies many reflections in a single update.",
    equation: "A = QR",
  },
  eigh: {
    board: 775, rank: 4,
    title: "Symmetric<br>eigensolver",
    subtitle: "Find the eigenvalues and eigenvectors of a real symmetric matrix. See how the GPU breaks one large problem into smaller independent solves.",
    equation: "A = QΛQ<sup>T</sup>",
  },
};

function algorithmFromLocation() {
  const value = new URLSearchParams(location.search).get("algorithm");
  return Object.hasOwn(covers, value) ? value : "cholesky";
}

function renderCover(algorithm) {
  const art = $("factor-art");
  if (art.dataset.algorithm === algorithm) return;
  const initial = !art.dataset.algorithm;
  art.dataset.algorithm = algorithm;
  renderFactorArt(algorithm);
  if (initial && algorithm === "cholesky") return;
  const cover = covers[algorithm];
  $("leaderboard-rank").textContent = "#" + cover.rank;
  $("leaderboard-link").href = `https://www.gpumode.com/leaderboard/${cover.board}?tab=rankings`;
  $("tutorial-title").innerHTML = cover.title;
  $("tutorial-subtitle").textContent = cover.subtitle;
  $("tutorial-equation").innerHTML = cover.equation;
  document.querySelectorAll(".algorithm-picker button").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.dataset.algorithm === algorithm));
  });
}

renderCover(algorithmFromLocation());

function toggleTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  $("theme").setAttribute("aria-pressed", String(dark));
  document.querySelector('meta[name="theme-color"]').content = dark ? "#10131b" : "#ffffff";
}
toggleTheme(document.documentElement.dataset.theme === "dark");
$("theme").onclick = () => {
  toggleTheme(document.documentElement.dataset.theme !== "dark");
  try { localStorage.setItem("linalg-theme", document.documentElement.dataset.theme); } catch {}
};

for (const id of ["menu", "contents-toggle"]) {
  const control = $(id);
  const panel = $(control.getAttribute("aria-controls"));
  function close() {
    control.setAttribute("aria-expanded", "false");
    panel.classList.remove("is-open");
  }
  control.onclick = () => control.setAttribute("aria-expanded", String(panel.classList.toggle("is-open")));
  document.addEventListener("click", (event) => {
    if (!control.contains(event.target)) close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && panel.classList.contains("is-open")) {
      close();
      control.focus();
    }
  });
  panel.addEventListener("focusout", (event) => {
    if (event.relatedTarget && !panel.contains(event.relatedTarget) && event.relatedTarget !== control) close();
  });
}

function selectCover() {
  renderCover(algorithmFromLocation());
  window.dispatchEvent(new Event("algorithmchange"));
}

document.querySelectorAll(".algorithm-picker button").forEach((button) => {
  button.onclick = () => {
    if (button.dataset.algorithm === algorithmFromLocation()) return;
    const url = new URL(location.href);
    url.searchParams.set("algorithm", button.dataset.algorithm);
    url.hash = "";
    history.pushState(null, "", url);
    selectCover();
  };
});
window.addEventListener("popstate", selectCover);

// Let the cover paint and respond to input independently of the numerical
// examples. Ordered script loading preserves the static, build-free site.
function loadTutorial() {
  const styles = document.createElement("link");
  styles.rel = "stylesheet";
  styles.href = "lessons.css?v=20261227-3";
  document.head.append(styles);
  for (const name of ["matrix-states", "kernel-microscopes", "app"]) {
    const script = document.createElement("script");
    script.async = false;
    script.src = name + ".js?v=20261227-2";
    script.onerror = () => {
      $("tutorial").textContent = "The tutorial could not load. Check your connection and reload the page.";
    };
    document.head.append(script);
  }
}

if (location.hash) loadTutorial();
else requestAnimationFrame(() => requestAnimationFrame(loadTutorial));
