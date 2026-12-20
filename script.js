const userRatings = {};
const posterCache = {};
let searchTimer = null;
let benchData = null;

function navigate(view) {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  ["home", "rate", "recommend", "users", "bench"].forEach((v) => {
    document.getElementById("view-" + v).classList.toggle("hidden", v !== view);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (view === "recommend") {
    renderTasteStrip();
    if (Object.keys(userRatings).length > 0) {
      runRecommend();
    } else {
      document.getElementById("rec-stats").classList.add("hidden");
      document.getElementById("rec-results").innerHTML =
        '<p class="muted-text">No ratings yet. Go to <strong>Rate</strong> to pick and rate a few films.</p>';
    }
  }
  if (view === "bench" && !benchData) {
    loadBenchmarks();
  }
}

function syncEngineControls() {
  const eng = document.getElementById("cfg-engine").value;
  const simSel = document.getElementById("cfg-sim");
  document.getElementById("ctrl-user-norm").classList.toggle("hidden", eng !== "user_knn");
  document.getElementById("ctrl-user-sig").classList.toggle("hidden", eng !== "user_knn");
  document.getElementById("ctrl-item-extra").classList.toggle("hidden", eng !== "item_knn");

  if (eng === "user_knn") {
    simSel.innerHTML =
      '<option value="pearson">Pearson (Co-rated)</option>' +
      '<option value="cosine">Raw Cosine</option>';
  } else if (eng === "item_knn") {
    simSel.innerHTML =
      '<option value="adjusted_cosine">Adjusted Cosine</option>' +
      '<option value="cosine">Pure Cosine</option>' +
      '<option value="pearson">Pearson (Co-rated)</option>';
  } else {
    simSel.innerHTML = '<option value="none">Non-Personalized</option>';
  }
}

async function fetchPosters(itemIds) {
  const missing = itemIds.filter((id) => !(String(id) in posterCache));
  if (missing.length > 0) {
    try {
      const res = await fetch("/api/posters", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_ids: missing }),
      });
      const data = await res.json();
      Object.assign(posterCache, data);
    } catch (_) {
      // Ignore transient network errors; fallback cards remain visible
    }
  }
  itemIds.forEach((id) => {
    const url = posterCache[String(id)];
    if (!url) return;
    document.querySelectorAll(`[data-poster-id="${id}"]`).forEach((box) => {
      if (!box.querySelector("img")) {
        const img = document.createElement("img");
        img.src = url;
        img.alt = "";
        img.decoding = "async";
        img.onload = () => {
          const fb = box.querySelector(".poster-fallback");
          if (fb) fb.remove();
        };
        box.prepend(img);
      }
    });
  });
}

function seedPosterCache(items) {
  items.forEach((m) => {
    if (m.poster_url) posterCache[String(m.item_id)] = m.poster_url;
  });
}

async function initApp() {
  const [gRes, mRes] = await Promise.all([
    fetch("/api/genres"),
    fetch("/api/movies?sort=popular&limit=18"),
  ]);
  const gData = await gRes.json();
  const opts = gData.genres.map((g) => `<option value="${g}">${g}</option>`).join("");
  document.getElementById("movie-genre").innerHTML = opts;
  document.getElementById("cfg-rec-genre").innerHTML = opts;

  const mData = await mRes.json();
  seedPosterCache(mData.items);
  const mosaic = document.getElementById("hero-mosaic");
  mosaic.innerHTML = mData.items
    .map(
      (m) => `
      <div class="mosaic-poster" data-poster-id="${m.item_id}">
        ${m.poster_url ? `<img src="${m.poster_url}" alt="" decoding="async" />` : `<div class="poster-fallback">${m.title}</div>`}
      </div>`
    )
    .join("");
  fetchPosters(mData.items.filter((m) => !m.poster_url).map((m) => m.item_id));
}

function debouncedLoadMovies() {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(loadMovies, 220);
}

async function loadMovies() {
  const q = encodeURIComponent(document.getElementById("movie-search").value);
  const g = encodeURIComponent(document.getElementById("movie-genre").value || "All");
  const s = encodeURIComponent(document.getElementById("movie-sort").value);
  const res = await fetch(`/api/movies?search=${q}&genre=${g}&sort=${s}&limit=24`);
  const data = await res.json();

  document.getElementById("catalog-count").textContent = `${data.total.toLocaleString("en-US")} films`;
  const grid = document.getElementById("movie-grid");

  if (!data.items.length) {
    grid.innerHTML = '<p class="muted-text">No movies matched your filter.</p>';
    return;
  }

  seedPosterCache(data.items);
  grid.innerHTML = data.items
    .map((m) => {
      const cur = userRatings[m.item_id]?.rating || 0;
      const chips = m.genres
        .slice(0, 2)
        .map((genre) => `<span class="genre-chip">${genre}</span>`)
        .join("");

      const stars = [1, 2, 3, 4, 5]
        .map(
          (v) =>
            `<button class="star-btn ${v <= cur ? "active" : ""}" data-val="${v}"
              onmouseenter="previewStars(this, ${v})"
              onmouseleave="clearStarPreview(this)"
              onclick='setRating(${m.item_id}, ${JSON.stringify(m.title)}, ${v})'>★</button>`
        )
        .join("");

      return `
        <article class="poster-card ${cur ? "rated" : ""}">
          <div class="poster-media" data-poster-id="${m.item_id}">
            ${m.poster_url ? `<img src="${m.poster_url}" alt="" decoding="async" />` : `<div class="poster-fallback">${m.title}</div>`}
            <span class="poster-badge">${m.mean_rating} ★</span>
          </div>
          <div class="poster-body">
            <div>
              <div class="movie-title">${m.title}</div>
              <div class="movie-meta">${m.rating_count.toLocaleString("en-US")} ratings</div>
              <div class="chip-row">${chips}</div>
            </div>
            <div class="stars">${stars}</div>
          </div>
        </article>`;
    })
    .join("");

  fetchPosters(data.items.filter((m) => !m.poster_url).map((m) => m.item_id));
}

function previewStars(btn, val) {
  btn.parentElement.querySelectorAll(".star-btn").forEach((b) => {
    b.classList.toggle("preview", Number(b.dataset.val) <= val);
  });
}

function clearStarPreview(btn) {
  btn.parentElement.querySelectorAll(".star-btn").forEach((b) => b.classList.remove("preview"));
}

function setRating(id, title, rating) {
  if (userRatings[id]?.rating === rating) {
    delete userRatings[id];
  } else {
    userRatings[id] = { title, rating };
  }
  updateRatingCounters();
  loadMovies();
}

function updateRatingCounters() {
  const count = Object.keys(userRatings).length;
  document.getElementById("nav-rated-badge").textContent = count;
  document.getElementById("float-count").textContent = `${count} film${count === 1 ? "" : "s"} rated`;
  document.getElementById("rate-floating-bar").classList.toggle("hidden", count === 0);
}

function renderTasteStrip() {
  const entries = Object.entries(userRatings);
  const strip = document.getElementById("rec-taste-strip");
  if (!entries.length) {
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = entries
    .map(
      ([id, obj]) => `
      <span class="taste-pill">
        <strong>${obj.title}</strong> · ${obj.rating}★
        <button title="Remove" onclick="removeRatingAndRefresh(${id})">×</button>
      </span>`
    )
    .join("");
}

function removeRatingAndRefresh(id) {
  delete userRatings[id];
  updateRatingCounters();
  renderTasteStrip();
  if (Object.keys(userRatings).length > 0) {
    runRecommend();
  } else {
    document.getElementById("rec-stats").classList.add("hidden");
    document.getElementById("rec-results").innerHTML =
      '<p class="muted-text">All ratings cleared. Go back to <strong>1. Rate Films</strong> to pick movies.</p>';
  }
}

function clearRatings() {
  Object.keys(userRatings).forEach((k) => delete userRatings[k]);
  updateRatingCounters();
  loadMovies();
}

function goToRecommendations() {
  navigate("recommend");
}

function runRecommendIfReady() {
  if (Object.keys(userRatings).length > 0) {
    runRecommend();
  }
}

async function runRecommend() {
  const ratingsPayload = {};
  for (const [id, obj] of Object.entries(userRatings)) {
    ratingsPayload[id] = obj.rating;
  }
  if (!Object.keys(ratingsPayload).length) return;

  const res = await fetch("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ratings: ratingsPayload,
      engine: document.getElementById("cfg-engine").value,
      similarity: document.getElementById("cfg-sim").value,
      k: Number(document.getElementById("cfg-k").value),
      normalization: document.getElementById("cfg-norm").value,
      significance_weighting: document.getElementById("cfg-sig").checked,
      model_size: document.getElementById("cfg-modelsize").value || null,
      genre_filter: document.getElementById("cfg-rec-genre").value || "All",
      top_n: 12,
    }),
  });

  const data = await res.json();
  const statsEl = document.getElementById("rec-stats");
  const resEl = document.getElementById("rec-results");

  if (data.error) {
    statsEl.classList.add("hidden");
    resEl.innerHTML = `<p class="error-text">${data.error}</p>`;
    return;
  }

  statsEl.classList.remove("hidden");
  statsEl.innerHTML = `
    <span><strong>Based on:</strong> ${data.num_rated} ratings</span>
    <span><strong>Coverage:</strong> ${data.coverage_percent}% (${data.covered_candidates}/${data.num_candidates})</span>
    <span><strong>Compute time:</strong> ${data.latency_ms} ms</span>
  `;

  seedPosterCache(data.recommendations);
  resEl.innerHTML = data.recommendations
    .map(
      (r, i) => `
      <article class="poster-card">
        <div class="poster-media" data-poster-id="${r.item_id}">
          ${r.poster_url ? `<img src="${r.poster_url}" alt="" decoding="async" />` : `<div class="poster-fallback">${r.title}</div>`}
          <span class="poster-badge pred">#${i + 1} · ${r.predicted_rating.toFixed(2)} ★</span>
        </div>
        <div class="poster-body">
          <div>
            <div class="movie-title">${r.title}</div>
            <div class="chip-row">${r.genres
              .slice(0, 2)
              .map((g) => `<span class="genre-chip">${g}</span>`)
              .join("")}</div>
          </div>
          <div class="rec-explain">${r.explanation}</div>
        </div>
      </article>`
    )
    .join("");

  fetchPosters(data.recommendations.filter((r) => !r.poster_url).map((r) => r.item_id));
}

async function inspectUser() {
  const uid = document.getElementById("inspect-uid").value;
  const eng = document.getElementById("inspect-engine").value;
  const res = await fetch(`/api/user/${uid}?engine=${eng}`);
  const data = await res.json();
  const out = document.getElementById("inspect-output");

  if (data.error) {
    out.innerHTML = `<p class="error-text">${data.error}</p>`;
    return;
  }

  out.innerHTML = `
    <div class="stats-strip">
      <span><strong>User #${data.user_id}</strong></span>
      <span><strong>Total Rated:</strong> ${data.total_rated}</span>
      <span><strong>Mean Rating:</strong> ${data.user_mean}★</span>
      <span><strong>Coverage:</strong> ${data.coverage_percent}%</span>
      <span><strong>Latency:</strong> ${data.latency_ms} ms</span>
    </div>
    <h3 style="margin:0 0 12px;font-size:1rem;">Top-10 Recommendations</h3>
    <div class="poster-grid">
      ${data.recommendations
        .map(
          (r, i) => `
          <article class="poster-card">
            <div class="poster-media" data-poster-id="${r.item_id}">
              <div class="poster-fallback">${r.title}</div>
              <span class="poster-badge pred">#${i + 1} · ${r.predicted_rating.toFixed(2)} ★</span>
            </div>
            <div class="poster-body">
              <div class="movie-title">${r.title}</div>
              <div class="rec-explain">${r.explanation}</div>
            </div>
          </article>`
        )
        .join("")}
    </div>`;

  fetchPosters(data.recommendations.filter((r) => !r.poster_url).map((r) => r.item_id));
}

async function loadBenchmarks() {
  try {
    const res = await fetch("/api/benchmarks");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    benchData = await res.json();
  } catch (err) {
    document.getElementById("bench-summary").innerHTML =
      `<span class="error-text">Failed to load benchmarks (${err.message}). Restart <code>python web.py</code> and refresh.</span>`;
    return;
  }
  const s = benchData.summary || {};
  const keys = Object.keys(benchData.tables || {});

  if (!keys.length) {
    document.getElementById("bench-summary").innerHTML =
      '<span>No benchmark results found yet. Run <code>python run_all_experiments.py</code> and <code>python generate_figures.py</code> to generate tables and charts.</span>';
    document.getElementById("bench-table-wrap").innerHTML = "";
    document.getElementById("bench-figures").innerHTML = "";
    return;
  }

  document.getElementById("bench-summary").innerHTML = `
    <span><strong>Users:</strong> ${s.num_users ?? "—"}</span>
    <span><strong>Items:</strong> ${s.num_items ?? "—"}</span>
    <span><strong>Ratings:</strong> ${s.num_ratings ? Number(s.num_ratings).toLocaleString("en-US") : "—"}</span>
    <span><strong>Sparsity:</strong> ${s.matrix_sparsity_percent ? Number(s.matrix_sparsity_percent).toFixed(2) + "%" : "—"}</span>
  `;

  document.getElementById("bench-select").innerHTML = keys.map((k) => `<option value="${k}">${k}</option>`).join("");
  renderBenchmarkTable();

  const figs = [
    "fig0_eda.png",
    "fig_H1_user_similarity.png",
    "fig_H2_significance_weighting.png",
    "fig_H3a_best_n.png",
    "fig_H3b_threshold.png",
    "fig_H4_normalization.png",
    "fig_H5_baselines.png",
    "fig_S1_item_similarity.png",
    "fig_S2_item_neighbourhood.png",
    "fig_S3_density_sweep.png",
    "fig_S4_model_size.png",
  ];
  document.getElementById("bench-figures").innerHTML = figs
    .map(
      (f) => `
      <div class="fig-card">
        <div class="movie-meta">${f}</div>
        <img src="/figures/${f}" alt="${f}" />
      </div>`
    )
    .join("");
}

function renderBenchmarkTable() {
  const key = document.getElementById("bench-select").value;
  const rows = benchData.tables[key] || [];
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  document.getElementById("bench-table-wrap").innerHTML = `
    <table>
      <thead><tr>${cols.map((c) => `<th>${c}</th>`).join("")}</tr></thead>
      <tbody>${rows
        .map(
          (r) =>
            `<tr>${cols
              .map((c) => {
                const v = r[c];
                return `<td>${typeof v === "number" ? Number(v).toFixed(4) : v}</td>`;
              })
              .join("")}</tr>`
        )
        .join("")}</tbody>
    </table>`;
}

initApp().then(loadMovies);
syncEngineControls();
