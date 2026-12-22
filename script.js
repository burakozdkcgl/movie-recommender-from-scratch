const userRatings = {};
const posterCache = {};
const lastRecMap = {};

let searchTimer = null;
let currentView = "home";
let movieOffset = 0;
const MOVIE_LIMIT = 24;
let movieTotal = 0;
let ratedOnlyMode = false;
let compareMode = false;

function showToast(msg) {
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = msg;
  container.appendChild(el);
  setTimeout(() => el.remove(), 2600);
}

function navigate(view, pushHash = true) {
  const valid = ["home", "rate", "recommend", "users"];
  if (!valid.includes(view)) view = "home";
  currentView = view;

  if (pushHash && window.location.hash !== `#${view}`) {
    history.replaceState(null, "", `#${view}`);
  }

  document.querySelector(".floating-nav").classList.toggle("hidden", view === "home" || view === "users");
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  valid.forEach((v) => {
    document.getElementById("view-" + v).classList.toggle("hidden", v !== view);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });

  if (view === "recommend") {
    renderTasteStrip();
    if (Object.keys(userRatings).length > 0) {
      runRecommend();
    } else {
      document.getElementById("rec-stats").classList.add("hidden");
      document.getElementById("rec-compare-wrap").classList.add("hidden");
      document.getElementById("rec-results").classList.remove("hidden");
      document.getElementById("rec-results").innerHTML =
        '<p class="muted-text">No ratings yet. Go to <strong>Rate</strong> to pick and rate a few films.</p>';
    }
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
      // Ignore transient network errors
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
  updateRatingCounters();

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

  const hashView = window.location.hash.replace("#", "");
  if (hashView && hashView !== "home") {
    navigate(hashView, false);
  }
}

function debouncedLoadMovies(reset = true) {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => loadMovies(reset), 200);
}

function renderMovieCardHtml(m) {
  const cur = userRatings[m.item_id]?.rating || 0;
  const chips = (m.genres || [])
    .slice(0, 2)
    .map((genre) => `<span class="genre-chip" onclick="filterByGenre('${genre}')">${genre}</span>`)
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

  const url = m.poster_url || posterCache[String(m.item_id)] || "";
  return `
    <article class="poster-card ${cur ? "rated" : ""}" data-card-id="${m.item_id}">
      <div class="poster-media" data-poster-id="${m.item_id}" onclick="openMovieModal(${m.item_id})">
        ${url ? `<img src="${url}" alt="" decoding="async" />` : `<div class="poster-fallback">${m.title}</div>`}
        <span class="poster-badge">${m.mean_rating} ★</span>
      </div>
      <div class="poster-body">
        <div>
          <div class="movie-title" onclick="openMovieModal(${m.item_id})">${m.title}</div>
          <div class="movie-meta">${m.rating_count.toLocaleString("en-US")} ratings</div>
          <div class="chip-row">${chips}</div>
        </div>
        <div class="stars">${stars}</div>
      </div>
    </article>`;
}

async function loadMovies(reset = true) {
  if (reset) movieOffset = 0;

  const grid = document.getElementById("movie-grid");
  const loadMoreWrap = document.getElementById("load-more-wrap");

  if (ratedOnlyMode) {
    const entries = Object.entries(userRatings);
    document.getElementById("catalog-count").textContent = `${entries.length} rated`;
    loadMoreWrap.classList.add("hidden");
    if (!entries.length) {
      grid.innerHTML = '<p class="muted-text">You have not rated any films yet.</p>';
      return;
    }
    const items = await Promise.all(
      entries.map(async ([id]) => {
        const res = await fetch(`/api/movie/${id}`);
        const d = await res.json();
        return d.movie;
      })
    );
    const valid = items.filter(Boolean);
    seedPosterCache(valid);
    grid.innerHTML = valid.map(renderMovieCardHtml).join("");
    fetchPosters(valid.filter((m) => !m.poster_url && !posterCache[String(m.item_id)]).map((m) => m.item_id));
    return;
  }

  const q = encodeURIComponent(document.getElementById("movie-search").value);
  const g = encodeURIComponent(document.getElementById("movie-genre").value || "All");
  const s = encodeURIComponent(document.getElementById("movie-sort").value);

  if (reset && !grid.children.length) {
    grid.innerHTML = Array.from({ length: 8 }, () => '<div class="skeleton-card"></div>').join("");
  }

  const res = await fetch(`/api/movies?search=${q}&genre=${g}&sort=${s}&limit=${MOVIE_LIMIT}&offset=${movieOffset}`);
  const data = await res.json();
  movieTotal = data.total;

  document.getElementById("catalog-count").textContent = `${data.total.toLocaleString("en-US")} films`;

  if (reset && !data.items.length) {
    grid.innerHTML = '<p class="muted-text">No movies matched your filter.</p>';
    loadMoreWrap.classList.add("hidden");
    return;
  }

  seedPosterCache(data.items);
  const html = data.items.map(renderMovieCardHtml).join("");
  if (reset) {
    grid.innerHTML = html;
  } else {
    grid.insertAdjacentHTML("beforeend", html);
  }

  movieOffset += data.items.length;
  loadMoreWrap.classList.toggle("hidden", movieOffset >= movieTotal);
  fetchPosters(data.items.filter((m) => !m.poster_url).map((m) => m.item_id));
}

function loadMoreMovies() {
  loadMovies(false);
}

function filterByGenre(genre) {
  document.getElementById("movie-genre").value = genre;
  ratedOnlyMode = false;
  document.getElementById("btn-only-rated").classList.remove("active-toggle");
  loadMovies(true);
}

function toggleRatedOnly() {
  ratedOnlyMode = !ratedOnlyMode;
  document.getElementById("btn-only-rated").classList.toggle("active-toggle", ratedOnlyMode);
  loadMovies(true);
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
  const removed = userRatings[id]?.rating === rating;
  if (removed) {
    delete userRatings[id];
    showToast(`Removed rating for ${title}`);
  } else {
    userRatings[id] = { title, rating };
    showToast(`Rated ${title} · ${rating}★`);
  }
  updateRatingCounters();

  const cur = userRatings[id]?.rating || 0;
  document.querySelectorAll(`[data-card-id="${id}"]`).forEach((card) => {
    card.classList.toggle("rated", cur > 0);
    card.querySelectorAll(".star-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.val) <= cur);
    });
  });

  if (ratedOnlyMode && removed) {
    loadMovies(true);
  }
}

function updateRatingCounters() {
  const count = Object.keys(userRatings).length;
  document.getElementById("nav-rated-badge").textContent = count;
  document.getElementById("float-count").textContent = `${count} film${count === 1 ? "" : "s"} rated`;
  document.getElementById("rate-floating-bar").classList.toggle("hidden", count === 0);
  const onlyBtn = document.getElementById("btn-only-rated");
  if (onlyBtn) onlyBtn.textContent = `Rated Only (${count})`;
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
    document.getElementById("rec-compare-wrap").classList.add("hidden");
    document.getElementById("rec-results").classList.remove("hidden");
    document.getElementById("rec-results").innerHTML =
      '<p class="muted-text">All ratings cleared. Go back to <strong>Rate</strong> to pick movies.</p>';
  }
}

function clearRatings() {
  Object.keys(userRatings).forEach((k) => delete userRatings[k]);
  updateRatingCounters();
  ratedOnlyMode = false;
  document.getElementById("btn-only-rated").classList.remove("active-toggle");
  loadMovies(true);
  showToast("All ratings cleared");
}

function goToRecommendations() {
  navigate("recommend");
}

function toggleCompareMode() {
  compareMode = !compareMode;
  document.getElementById("btn-compare-toggle").classList.toggle("active-toggle", compareMode);
  runRecommendIfReady();
}

function runRecommendIfReady() {
  if (Object.keys(userRatings).length > 0) {
    runRecommend();
  }
}

function renderExplainFactors(r, engine) {
  const factors = r.explain_factors || [];
  if (!factors.length) {
    return `<div class="explain-box"><div class="factor-top"><span>${r.explanation}</span></div></div>`;
  }

  if (engine === "bias_from_mean") {
    return `
      <div class="explain-box">
        ${factors
          .map(
            (f) => `
          <div class="factor-top">
            <span class="factor-name">${f.label}</span>
            <span class="factor-score">${f.value > 0 && f.kind === "bias" ? "+" + f.value : f.value}</span>
          </div>`
          )
          .join("")}
      </div>`;
  }

  const rows = factors.slice(0, 2).map((f) => {
    if ("sim" in f) {
      const pct = Math.min(100, Math.max(8, Math.round(f.sim * 100)));
      return `
        <div class="factor-row">
          <div class="factor-top">
            <span class="factor-name">${f.title} (${f.rating}★)</span>
            <span class="factor-score">${pct}%</span>
          </div>
          <div class="factor-bar"><div class="factor-fill" style="width:${pct}%"></div></div>
        </div>`;
    }
    const wAbs = Math.min(100, Math.max(8, Math.round(Math.abs(f.weight) * 100)));
    return `
      <div class="factor-row">
        <div class="factor-top">
          <span class="factor-name">User #${f.user_id} (${f.rating}★, n=${f.n_co})</span>
          <span class="factor-score">${f.weight >= 0 ? "+" : ""}${f.weight.toFixed(2)}</span>
        </div>
        <div class="factor-bar"><div class="factor-fill" style="width:${wAbs}%"></div></div>
      </div>`;
  });

  return `
    <div class="explain-box">
      ${rows.join("")}
      <button class="why-btn" onclick="openMovieModal(${r.item_id}, true)">Why recommended? →</button>
    </div>`;
}

async function runRecommend() {
  const ratingsPayload = {};
  for (const [id, obj] of Object.entries(userRatings)) {
    ratingsPayload[id] = obj.rating;
  }
  if (!Object.keys(ratingsPayload).length) return;

  const statsEl = document.getElementById("rec-stats");
  const resEl = document.getElementById("rec-results");
  const cmpEl = document.getElementById("rec-compare-wrap");

  const kVal = Number(document.getElementById("cfg-k").value);
  const genreFilter = document.getElementById("cfg-rec-genre").value || "All";

  if (compareMode) {
    resEl.classList.add("hidden");
    cmpEl.classList.remove("hidden");
    cmpEl.innerHTML = '<div class="skeleton-card"></div><div class="skeleton-card"></div>';

    const [itemRes, userRes] = await Promise.all([
      fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ratings: ratingsPayload,
          engine: "item_knn",
          similarity: "adjusted_cosine",
          k: kVal,
          genre_filter: genreFilter,
          top_n: 8,
        }),
      }).then((r) => r.json()),
      fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ratings: ratingsPayload,
          engine: "user_knn",
          similarity: "pearson",
          k: kVal,
          normalization: "deviation_from_mean",
          significance_weighting: true,
          genre_filter: genreFilter,
          top_n: 8,
        }),
      }).then((r) => r.json()),
    ]);

    statsEl.classList.remove("hidden");
    statsEl.innerHTML = `
      <span><strong>Compare Mode:</strong> Item-kNN (${itemRes.latency_ms ?? 0} ms) vs User-kNN (${userRes.latency_ms ?? 0} ms)</span>
      <span><strong>k:</strong> ${kVal}</span>
      <span><strong>Based on:</strong> ${Object.keys(ratingsPayload).length} ratings</span>
    `;

    const buildCol = (title, badge, data) => {
      const items = data.recommendations || [];
      seedPosterCache(items);
      return `
        <div class="compare-col">
          <div class="compare-head">
            <h3>${title}</h3>
            <span class="val-pill mono">${badge} · ${data.coverage_percent ?? 0}% cov</span>
          </div>
          <div class="compare-list">
            ${items
              .map((r, i) => {
                const url = r.poster_url || posterCache[String(r.item_id)] || "";
                return `
                  <div class="compare-item" onclick="openMovieModal(${r.item_id})">
                    <div class="compare-thumb" data-poster-id="${r.item_id}">
                      ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback"></div>`}
                    </div>
                    <div style="min-width:0;flex:1;">
                      <div class="movie-title">#${i + 1} · ${r.title}</div>
                      <div class="movie-meta">${r.explanation}</div>
                    </div>
                    <span class="val-pill mono">${r.predicted_rating.toFixed(2)}★</span>
                  </div>`;
              })
              .join("")}
          </div>
        </div>`;
    };

    cmpEl.innerHTML =
      buildCol("Item-Based kNN", "Sarwar 2001", itemRes) +
      buildCol("User-Based kNN", "Herlocker 1999", userRes);

    const allItems = [...(itemRes.recommendations || []), ...(userRes.recommendations || [])];
    fetchPosters(allItems.filter((r) => !r.poster_url).map((r) => r.item_id));
    return;
  }

  cmpEl.classList.add("hidden");
  resEl.classList.remove("hidden");
  resEl.innerHTML = Array.from({ length: 4 }, () => '<div class="skeleton-card"></div>').join("");

  const engine = document.getElementById("cfg-engine").value;
  const res = await fetch("/api/recommend", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ratings: ratingsPayload,
      engine,
      similarity: document.getElementById("cfg-sim").value,
      k: kVal,
      normalization: document.getElementById("cfg-norm").value,
      significance_weighting: document.getElementById("cfg-sig").checked,
      model_size: document.getElementById("cfg-modelsize").value || null,
      genre_filter: genreFilter,
      top_n: 12,
    }),
  });

  const data = await res.json();
  if (data.error) {
    statsEl.classList.add("hidden");
    resEl.innerHTML = `<p class="error-text">${data.error}</p>`;
    return;
  }

  statsEl.classList.remove("hidden");
  statsEl.innerHTML = `
    <span><strong>Based on:</strong> ${data.num_rated} ratings</span>
    <span><strong>Coverage:</strong> <span class="mono">${data.coverage_percent}%</span> (${data.covered_candidates}/${data.num_candidates})</span>
    <span><strong>Compute time:</strong> <span class="mono">${data.latency_ms} ms</span></span>
  `;

  seedPosterCache(data.recommendations);
  data.recommendations.forEach((r) => {
    lastRecMap[r.item_id] = { rec: r, engine };
  });

  resEl.innerHTML = data.recommendations
    .map((r, i) => {
      const matchPct = Math.round(((r.predicted_rating - 1) / 4) * 100);
      const url = r.poster_url || posterCache[String(r.item_id)] || "";
      return `
        <article class="poster-card">
          <div class="poster-media" data-poster-id="${r.item_id}" onclick="openMovieModal(${r.item_id}, true)">
            ${url ? `<img src="${url}" alt="" decoding="async" />` : `<div class="poster-fallback">${r.title}</div>`}
            <span class="poster-badge pred">#${i + 1} · ${r.predicted_rating.toFixed(2)} ★</span>
            <span class="poster-match">${matchPct}% Match</span>
          </div>
          <div class="poster-body">
            <div>
              <div class="movie-title" onclick="openMovieModal(${r.item_id}, true)">${r.title}</div>
              <div class="chip-row">${r.genres
                .slice(0, 2)
                .map((g) => `<span class="genre-chip">${g}</span>`)
                .join("")}</div>
            </div>
            ${renderExplainFactors(r, engine)}
          </div>
        </article>`;
    })
    .join("");

  fetchPosters(data.recommendations.filter((r) => !r.poster_url).map((r) => r.item_id));
}

async function openMovieModal(itemId, showExplain = false) {
  const modal = document.getElementById("movie-modal");
  const body = document.getElementById("modal-body");
  modal.classList.remove("hidden");
  body.innerHTML = '<p class="muted-text">Loading film details...</p>';

  const res = await fetch(`/api/movie/${itemId}`);
  const data = await res.json();
  if (data.error) {
    body.innerHTML = `<p class="error-text">${data.error}</p>`;
    return;
  }

  const m = data.movie;
  const similar = data.similar || [];
  seedPosterCache([m, ...similar]);

  const cur = userRatings[m.item_id]?.rating || 0;
  const starsHtml = [1, 2, 3, 4, 5]
    .map(
      (v) =>
        `<button class="star-btn ${v <= cur ? "active" : ""}" data-val="${v}"
          onclick='setRating(${m.item_id}, ${JSON.stringify(m.title)}, ${v}); openMovieModal(${m.item_id}, ${showExplain});'>★</button>`
    )
    .join("");

  const recInfo = showExplain ? lastRecMap[m.item_id] : null;
  const explainHtml = recInfo
    ? `
      <div class="card" style="margin-top:16px;background:var(--surface-2);">
        <div class="step-kicker">Mathematical Explanation</div>
        <div style="font-size:0.88rem;margin-bottom:8px;">
          Predicted Rating: <strong class="mono">${recInfo.rec.predicted_rating.toFixed(2)} ★</strong>
        </div>
        ${renderExplainFactors(recInfo.rec, recInfo.engine)}
      </div>`
    : "";

  const url = m.poster_url || posterCache[String(m.item_id)] || "";
  body.innerHTML = `
    <div class="modal-hero">
      <div class="modal-poster" data-poster-id="${m.item_id}">
        ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback">${m.title}</div>`}
      </div>
      <div>
        <span class="step-kicker">${m.year || "MovieLens-100K"}</span>
        <h2 id="modal-title" style="margin:2px 0 8px;">${m.title}</h2>
        <div class="stats-strip" style="margin-bottom:12px;">
          <span><strong>Mean:</strong> <span class="mono">${m.mean_rating} ★</span></span>
          <span><strong>Ratings:</strong> <span class="mono">${m.rating_count.toLocaleString("en-US")}</span></span>
        </div>
        <div class="chip-row" style="margin-bottom:14px;">
          ${(m.genres || []).map((g) => `<span class="genre-chip">${g}</span>`).join("")}
        </div>
        <div style="max-width:260px;">
          <div class="movie-meta" style="margin-bottom:6px;">Your Rating:</div>
          <div class="stars" style="border-top:none;padding-top:0;">${starsHtml}</div>
        </div>
        ${explainHtml}
      </div>
    </div>
    ${
      similar.length
        ? `
      <div style="margin-top:22px;">
        <div class="step-kicker">Similar Films (Adjusted Cosine)</div>
        <div class="modal-similar-grid">
          ${similar
            .map((s) => {
              const sUrl = s.poster_url || posterCache[String(s.item_id)] || "";
              return `
                <div class="history-card" style="min-width:0;max-width:none;" onclick="openMovieModal(${s.item_id})">
                  <div class="poster-media" data-poster-id="${s.item_id}">
                    ${sUrl ? `<img src="${sUrl}" alt="" />` : `<div class="poster-fallback">${s.title}</div>`}
                    <span class="poster-badge">${Math.round(s.similarity * 100)}%</span>
                  </div>
                  <div class="history-card-body">
                    <div class="history-card-title">${s.title}</div>
                  </div>
                </div>`;
            })
            .join("")}
        </div>
      </div>`
        : ""
    }
  `;

  fetchPosters([m, ...similar].filter((x) => !x.poster_url).map((x) => x.item_id));
}

function closeMovieModal() {
  document.getElementById("movie-modal").classList.add("hidden");
}

function closeModalOnBackdrop(e) {
  if (e.target.id === "movie-modal") closeMovieModal();
}

function inspectRandomUser() {
  const uid = Math.floor(Math.random() * 943) + 1;
  document.getElementById("inspect-uid").value = uid;
  inspectUser();
}

function loadSampleUser(uid) {
  document.getElementById("inspect-uid").value = uid;
  inspectUser();
}

async function inspectUser() {
  const uid = document.getElementById("inspect-uid").value;
  const eng = document.getElementById("inspect-engine").value;
  const out = document.getElementById("inspect-output");
  out.innerHTML = '<p class="muted-text">Loading user profile...</p>';

  const res = await fetch(`/api/user/${uid}?engine=${eng}`);
  const data = await res.json();

  if (data.error) {
    out.innerHTML = `<p class="error-text">${data.error}</p>`;
    return;
  }

  const history = data.history || [];
  const recs = data.recommendations || [];
  seedPosterCache([...history, ...recs]);

  out.innerHTML = `
    <div class="stats-strip">
      <span><strong>User #${data.user_id}</strong></span>
      <span><strong>Total Rated:</strong> <span class="mono">${data.total_rated}</span></span>
      <span><strong>Mean Rating:</strong> <span class="mono">${data.user_mean}★</span></span>
      <span><strong>Coverage:</strong> <span class="mono">${data.coverage_percent}%</span></span>
      <span><strong>Latency:</strong> <span class="mono">${data.latency_ms} ms</span></span>
    </div>

    <h3 style="margin:0 0 10px;font-size:0.96rem;">Top Rated History (${history.length} shown)</h3>
    <div class="history-strip">
      ${history
        .map((h) => {
          const url = h.poster_url || posterCache[String(h.item_id)] || "";
          return `
            <div class="history-card" onclick="openMovieModal(${h.item_id})">
              <div class="poster-media" data-poster-id="${h.item_id}">
                ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback">${h.title}</div>`}
                <span class="poster-badge">${h.user_rating} ★</span>
              </div>
              <div class="history-card-body">
                <div class="history-card-title">${h.title}</div>
              </div>
            </div>`;
        })
        .join("")}
    </div>

    <h3 style="margin:0 0 12px;font-size:0.96rem;">Top-10 Recommendations</h3>
    <div class="poster-grid">
      ${recs
        .map((r, i) => {
          const url = r.poster_url || posterCache[String(r.item_id)] || "";
          return `
            <article class="poster-card">
              <div class="poster-media" data-poster-id="${r.item_id}" onclick="openMovieModal(${r.item_id})">
                ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback">${r.title}</div>`}
                <span class="poster-badge pred">#${i + 1} · ${r.predicted_rating.toFixed(2)} ★</span>
              </div>
              <div class="poster-body">
                <div class="movie-title" onclick="openMovieModal(${r.item_id})">${r.title}</div>
                <div class="explain-box"><div class="factor-top"><span>${r.explanation}</span></div></div>
              </div>
            </article>`;
        })
        .join("")}
    </div>`;

  fetchPosters([...history, ...recs].filter((x) => !x.poster_url).map((x) => x.item_id));
}

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    closeMovieModal();
  }
  if (e.key === "/" && currentView === "rate" && document.activeElement.tagName !== "INPUT") {
    e.preventDefault();
    document.getElementById("movie-search").focus();
  }
});

window.addEventListener("hashchange", () => {
  const v = window.location.hash.replace("#", "") || "home";
  navigate(v, false);
});

initApp().then(() => loadMovies(true));
syncEngineControls();
