const userRatings = {};
const posterCache = {};
const lastRecMap = {};

let searchTimer = null;
let currentView = "home";
let movieOffset = 0;
const MOVIE_LIMIT = 24;
let movieTotal = 0;
let ratedOnlyMode = false;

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
      const emptyEl = document.getElementById("rec-empty");
      emptyEl.classList.remove("hidden");
      emptyEl.innerHTML =
        '<p class="muted-text">No ratings yet. Go to <strong>Rate</strong> to pick and rate a few films.</p>';
    }
  }
  if (view === "users" && !document.getElementById("inspect-output").innerHTML.trim()) {
    inspectUser();
  }
}

// Engine controls are always visible for dual Item-kNN & User-kNN view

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
  document.getElementById("user-cfg-genre").innerHTML = opts;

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
  const section = document.getElementById("rec-rated-section");
  const list = document.getElementById("rec-rated-list");
  if (!entries.length) {
    section.classList.add("hidden");
    list.innerHTML = "";
    return;
  }
  section.classList.remove("hidden");
  list.innerHTML = entries
    .map(([id, obj]) => {
      const url = posterCache[String(id)] || "";
      return `
        <div class="rated-bottom-card">
          <div class="compare-thumb" data-poster-id="${id}" onclick="openMovieModal(${id})" style="cursor:pointer;">
            ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback"></div>`}
          </div>
          <div style="min-width:0;flex:1;">
            <div class="movie-title" onclick="openMovieModal(${id})">${obj.title}</div>
            <div class="movie-meta mono" style="color:var(--accent-hover);">${obj.rating} ★</div>
          </div>
          <button class="rated-bottom-remove" title="Remove" onclick="removeRatingAndRefresh(${id})">×</button>
        </div>`;
    })
    .join("");
  fetchPosters(entries.filter(([id]) => !posterCache[String(id)]).map(([id]) => Number(id)));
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
    const emptyEl = document.getElementById("rec-empty");
    emptyEl.classList.remove("hidden");
    emptyEl.innerHTML =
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
  const emptyEl = document.getElementById("rec-empty");
  const cmpEl = document.getElementById("rec-compare-wrap");

  const kVal = Number(document.getElementById("cfg-k").value);
  const simVal = document.getElementById("cfg-sim").value;
  const normVal = document.getElementById("cfg-norm").value;
  const sigVal = document.getElementById("cfg-sig").checked;
  const modelSizeVal = document.getElementById("cfg-modelsize").value || null;
  const genreFilter = document.getElementById("cfg-rec-genre").value || "All";

  emptyEl.classList.add("hidden");
  cmpEl.classList.remove("hidden");
  cmpEl.innerHTML = '<div class="skeleton-card"></div><div class="skeleton-card"></div>';

  const [itemRes, userRes] = await Promise.all([
    fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ratings: ratingsPayload,
        engine: "item_knn",
        similarity: simVal,
        k: kVal,
        model_size: modelSizeVal,
        genre_filter: genreFilter,
        top_n: 10,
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
        normalization: normVal,
        significance_weighting: sigVal,
        genre_filter: genreFilter,
        top_n: 10,
      }),
    }).then((r) => r.json()),
  ]);

  statsEl.classList.remove("hidden");
  statsEl.innerHTML = `
    <span><strong>Based on:</strong> <span class="mono">${Object.keys(ratingsPayload).length}</span> ratings</span>
    <span><strong>Neighbors (k):</strong> <span class="mono">${kVal}</span></span>
    <span><strong>Item-kNN:</strong> <span class="mono">${itemRes.latency_ms ?? 0} ms</span></span>
    <span><strong>User-kNN:</strong> <span class="mono">${userRes.latency_ms ?? 0} ms</span></span>
  `;

  const buildCol = (title, engineKey, data) => {
    const items = data.recommendations || [];
    seedPosterCache(items);
    items.forEach((r) => {
      lastRecMap[r.item_id] = { rec: r, engine: engineKey };
    });
    return `
      <div class="compare-col">
        <div class="compare-head">
          <h3>${title}</h3>
          <span class="val-pill mono">${data.coverage_percent ?? 0}% coverage</span>
        </div>
        <div class="compare-list">
          ${
            items.length
              ? items
                  .map((r, i) => {
                    const matchPct = Math.round(((r.predicted_rating - 1) / 4) * 100);
                    const url = r.poster_url || posterCache[String(r.item_id)] || "";
                    return `
                      <div class="compare-item" onclick="openMovieModal(${r.item_id}, true)">
                        <div class="compare-thumb" data-poster-id="${r.item_id}">
                          ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback"></div>`}
                        </div>
                        <div class="compare-item-main">
                          <div class="compare-item-top">
                            <div class="movie-title"><span class="compare-rank mono">#${i + 1}</span> ${r.title}</div>
                            <span class="val-pill mono">${r.predicted_rating.toFixed(2)}★ · ${matchPct}%</span>
                          </div>
                          ${renderExplainFactors(r, engineKey)}
                        </div>
                      </div>`;
                  })
                  .join("")
              : '<p class="muted-text">No recommendations matched this filter.</p>'
          }
        </div>
      </div>`;
  };

  cmpEl.innerHTML =
    buildCol("Item-Based kNN", "item_knn", itemRes) +
    buildCol("User-Based kNN", "user_knn", userRes);

  const allItems = [...(itemRes.recommendations || []), ...(userRes.recommendations || [])];
  fetchPosters(allItems.filter((r) => !r.poster_url).map((r) => r.item_id));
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
      <div style="margin-top:14px;">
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
  const out = document.getElementById("inspect-output");

  document.querySelectorAll(".user-sample-card").forEach((el) => {
    el.classList.toggle("active", el.dataset.sampleUid === String(uid));
  });

  out.innerHTML = '<div class="compare-grid"><div class="skeleton-card"></div><div class="skeleton-card"></div></div>';

  const simVal = document.getElementById("user-cfg-sim").value;
  const kVal = Number(document.getElementById("user-cfg-k").value);
  const normVal = document.getElementById("user-cfg-norm").value;
  const sigVal = document.getElementById("user-cfg-sig").checked ? "1" : "0";
  const modelSizeVal = encodeURIComponent(document.getElementById("user-cfg-modelsize").value || "");
  const genreVal = encodeURIComponent(document.getElementById("user-cfg-genre").value || "All");

  const qsBase = `k=${kVal}&similarity=${simVal}&normalization=${normVal}&sig=${sigVal}&model_size=${modelSizeVal}&genre=${genreVal}`;
  const [itemData, userData] = await Promise.all([
    fetch(`/api/user/${uid}?engine=item_knn&${qsBase}`).then((r) => r.json()),
    fetch(`/api/user/${uid}?engine=user_knn&${qsBase}`).then((r) => r.json()),
  ]);

  if (itemData.error) {
    out.innerHTML = `<p class="error-text">${itemData.error}</p>`;
    return;
  }

  const history = itemData.history || [];
  const itemRecs = itemData.recommendations || [];
  const userRecs = userData.recommendations || [];
  seedPosterCache([...history, ...itemRecs, ...userRecs]);

  const buildCol = (title, engineKey, data) => {
    const items = data.recommendations || [];
    items.forEach((r) => {
      lastRecMap[r.item_id] = { rec: r, engine: engineKey };
    });
    return `
      <div class="compare-col">
        <div class="compare-head">
          <h3>${title}</h3>
          <span class="val-pill mono">${data.coverage_percent ?? 0}% coverage · ${data.latency_ms ?? 0} ms</span>
        </div>
        <div class="compare-list">
          ${
            items.length
              ? items
                  .map((r, i) => {
                    const matchPct = Math.round(((r.predicted_rating - 1) / 4) * 100);
                    const url = r.poster_url || posterCache[String(r.item_id)] || "";
                    return `
                      <div class="compare-item" onclick="openMovieModal(${r.item_id}, true)">
                        <div class="compare-thumb" data-poster-id="${r.item_id}">
                          ${url ? `<img src="${url}" alt="" />` : `<div class="poster-fallback"></div>`}
                        </div>
                        <div class="compare-item-main">
                          <div class="compare-item-top">
                            <div class="movie-title"><span class="compare-rank mono">#${i + 1}</span> ${r.title}</div>
                            <span class="val-pill mono">${r.predicted_rating.toFixed(2)}★ · ${matchPct}%</span>
                          </div>
                          ${renderExplainFactors(r, engineKey)}
                        </div>
                      </div>`;
                  })
                  .join("")
              : '<p class="muted-text">No recommendations available.</p>'
          }
        </div>
      </div>`;
  };

  out.innerHTML = `
    <div class="user-profile-banner">
      <div class="user-profile-id">
        <div class="user-avatar-lg" aria-hidden="true">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
            <circle cx="12" cy="7" r="4"/>
          </svg>
        </div>
        <div>
          <span class="step-kicker">MovieLens-100K Profile</span>
          <h3 style="margin:0;font-size:1.35rem;">User #${itemData.user_id}</h3>
        </div>
      </div>
      <div class="user-profile-metrics">
        <div class="user-metric-tile"><span>Total Rated</span><strong class="mono">${itemData.total_rated}</strong></div>
        <div class="user-metric-tile"><span>Mean Rating</span><strong class="mono">${itemData.user_mean} ★</strong></div>
        <div class="user-metric-tile"><span>Item-kNN</span><strong class="mono">${itemData.latency_ms} ms</strong></div>
        <div class="user-metric-tile"><span>User-kNN</span><strong class="mono">${userData.latency_ms ?? 0} ms</strong></div>
      </div>
    </div>

    <div class="compare-grid">
      ${buildCol("Item-Based kNN", "item_knn", itemData)}
      ${buildCol("User-Based kNN", "user_knn", userData)}
    </div>

    <div class="rated-bottom-section">
      <div class="step-kicker" style="margin-bottom:10px;">User #${itemData.user_id}'s Rated Films (${history.length} top shown)</div>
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
    </div>`;

  fetchPosters([...history, ...itemRecs, ...userRecs].filter((x) => !x.poster_url).map((x) => x.item_id));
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
