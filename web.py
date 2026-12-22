"""
Flask Web Entry Point (`web.py`) for the MovieLens-100K Recommender.

Adds a standalone web interface, pre-trained `.npz` artifact caching, and
REST API on top of the existing project without modifying any existing file.

Run with:
    python web.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "ui"
sys.path.insert(0, str(BASE_DIR / "src"))

from baselines import NonPersonalizedBaselineRecommender
from data_pipeline import (
    build_id_mappings,
    build_zero_indexed_rating_matrix,
    clean_and_audit_ratings_dataframe,
    download_and_extract_movielens_100k,
    load_movielens_ratings_and_movies,
)
from item_knn import ItemBasedCollaborativeFilteringEngine
from user_knn import UserBasedCollaborativeFilteringEngine

GENRE_NAMES: Tuple[str, ...] = (
    "unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
)


def _load_movies_with_genres(dataset_dir: Path, ratings_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Parse `u.item` (all 24 columns) and attach rating count & mean per film."""
    items_path = dataset_dir / "u.item"
    cols = ["item_id", "title", "release_date", "video_release_date", "imdb_url", *GENRE_NAMES]
    df = pd.read_csv(
        items_path,
        sep="|",
        encoding="latin-1",
        names=cols,
        engine="python",
    )

    stats = (
        ratings_df.groupby("item_id")["rating"]
        .agg(rating_count="count", mean_rating="mean")
        .reset_index()
    )
    merged = df.merge(stats, on="item_id", how="left")
    merged["rating_count"] = merged["rating_count"].fillna(0).astype(int)
    merged["mean_rating"] = merged["mean_rating"].fillna(0.0).astype(float)

    catalog: List[Dict[str, Any]] = []
    for _, row in merged.iterrows():
        genres = [g for g in GENRE_NAMES if int(row[g]) == 1 and g != "unknown"]
        release = str(row["release_date"]) if pd.notna(row["release_date"]) else ""
        year = release.split("-")[-1] if "-" in release else ""
        catalog.append(
            {
                "item_id": int(row["item_id"]),
                "title": str(row["title"]),
                "release_date": release,
                "year": year,
                "genres": genres,
                "rating_count": int(row["rating_count"]),
                "mean_rating": round(float(row["mean_rating"]), 2),
            }
        )
    return catalog


class RecommenderWebService:
    """In-memory serving layer backed by pre-trained `.npz` model artifacts."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        artifacts_dir: str | Path = "artifacts",
        results_dir: str | Path = "results",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir)
        self.results_dir = Path(results_dir)

        self.movies: List[Dict[str, Any]] = []
        self.movie_by_id: Dict[int, Dict[str, Any]] = {}
        self.item_id_to_idx: Dict[int, int] = {}
        self.idx_to_item_id: Dict[int, int] = {}
        self.user_id_to_idx: Dict[int, int] = {}
        self.idx_to_user_id: Dict[int, int] = {}

        self.rating_matrix: np.ndarray | None = None
        self.rated_mask: np.ndarray | None = None
        self.user_means: np.ndarray | None = None
        self.user_stds: np.ndarray | None = None
        self.user_centered: np.ndarray | None = None
        self.user_zscore: np.ndarray | None = None
        self.global_mean: float = 3.53
        self.item_means: np.ndarray | None = None
        self.item_mean_deviations: np.ndarray | None = None
        self.item_sim_matrices: Dict[str, np.ndarray] = {}
        self.poster_cache: Dict[str, str] = {}
        self.poster_cache_path = self.artifacts_dir / "posters_cache.json"

    def ensure_ready(self) -> None:
        """Load cached artifacts from disk, or pre-train and save them if missing."""
        npz_path = self.artifacts_dir / "cf_artifacts.npz"
        catalog_path = self.artifacts_dir / "movies_catalog.json"

        if not npz_path.exists() or not catalog_path.exists():
            self._build_and_save_artifacts(npz_path, catalog_path)

        self._load_artifacts(npz_path, catalog_path)

    def _build_and_save_artifacts(self, npz_path: Path, catalog_path: Path) -> None:
        """Fit all engines on full cleaned MovieLens-100K and persist to disk."""
        print("[Artifacts] Building pre-trained CF artifacts (first-time setup)...")
        t0 = time.perf_counter()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        dataset_dir = download_and_extract_movielens_100k(self.data_dir)
        raw_ratings_df, _ = load_movielens_ratings_and_movies(dataset_dir)
        ratings_df, _, _ = clean_and_audit_ratings_dataframe(raw_ratings_df)

        catalog = _load_movies_with_genres(dataset_dir, ratings_df)
        user_id_to_idx, item_id_to_idx = build_id_mappings(ratings_df)
        num_users = len(user_id_to_idx)
        num_items = len(item_id_to_idx)

        full_matrix = build_zero_indexed_rating_matrix(
            ratings_df,
            num_users=num_users,
            num_items=num_items,
            user_id_to_idx=user_id_to_idx,
            item_id_to_idx=item_id_to_idx,
        )

        item_sims: Dict[str, np.ndarray] = {}
        for sim_kind in ("adjusted_cosine", "cosine", "pearson"):
            eng = ItemBasedCollaborativeFilteringEngine(
                similarity_kind=sim_kind, neighbourhood_size=30, model_size=None
            ).fit(full_matrix)
            assert eng.similarity_matrix_ is not None
            item_sims[sim_kind] = eng.similarity_matrix_.astype(np.float32)

        user_dev_eng = UserBasedCollaborativeFilteringEngine(
            similarity_kind="pearson", normalization="deviation_from_mean"
        ).fit(full_matrix)
        user_z_eng = UserBasedCollaborativeFilteringEngine(
            similarity_kind="pearson", normalization="z_score"
        ).fit(full_matrix)

        base_eng = NonPersonalizedBaselineRecommender(strategy="bias_from_mean").fit(full_matrix)

        assert user_dev_eng.rated_mask_ is not None
        assert user_dev_eng.user_means_ is not None
        assert user_dev_eng.user_stds_ is not None
        assert user_dev_eng.normalized_matrix_ is not None
        assert user_z_eng.normalized_matrix_ is not None
        assert base_eng.item_means_ is not None
        assert base_eng.item_mean_deviations_ is not None

        np.savez_compressed(
            npz_path,
            rating_matrix=np.where(user_dev_eng.rated_mask_, full_matrix, np.nan).astype(np.float32),
            rated_mask=user_dev_eng.rated_mask_,
            user_means=user_dev_eng.user_means_.astype(np.float32),
            user_stds=user_dev_eng.user_stds_.astype(np.float32),
            user_centered=user_dev_eng.normalized_matrix_.astype(np.float32),
            user_zscore=user_z_eng.normalized_matrix_.astype(np.float32),
            global_mean=np.array([base_eng.global_mean_], dtype=np.float32),
            item_means=base_eng.item_means_.astype(np.float32),
            item_mean_deviations=base_eng.item_mean_deviations_.astype(np.float32),
            item_sim_adjusted_cosine=item_sims["adjusted_cosine"],
            item_sim_cosine=item_sims["cosine"],
            item_sim_pearson=item_sims["pearson"],
            user_ids=np.array(sorted(user_id_to_idx.keys()), dtype=np.int32),
            item_ids=np.array(sorted(item_id_to_idx.keys()), dtype=np.int32),
        )

        with open(catalog_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, ensure_ascii=False)

        elapsed = time.perf_counter() - t0
        print(f"[Artifacts] Saved {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB) in {elapsed:.2f}s.")

    def _load_artifacts(self, npz_path: Path, catalog_path: Path) -> None:
        with open(catalog_path, "r", encoding="utf-8") as f:
            self.movies = json.load(f)
        self.movie_by_id = {m["item_id"]: m for m in self.movies}

        data = np.load(npz_path)
        self.rating_matrix = data["rating_matrix"].astype(np.float64)
        self.rated_mask = data["rated_mask"].astype(bool)
        self.user_means = data["user_means"].astype(np.float64)
        self.user_stds = data["user_stds"].astype(np.float64)
        self.user_centered = data["user_centered"].astype(np.float64)
        self.user_zscore = data["user_zscore"].astype(np.float64)
        self.global_mean = float(data["global_mean"][0])
        self.item_means = data["item_means"].astype(np.float64)
        self.item_mean_deviations = data["item_mean_deviations"].astype(np.float64)

        self.item_sim_matrices = {
            "adjusted_cosine": data["item_sim_adjusted_cosine"].astype(np.float64),
            "cosine": data["item_sim_cosine"].astype(np.float64),
            "pearson": data["item_sim_pearson"].astype(np.float64),
        }

        user_ids = [int(u) for u in data["user_ids"]]
        item_ids = [int(i) for i in data["item_ids"]]
        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(user_ids)}
        self.idx_to_user_id = {idx: uid for idx, uid in enumerate(user_ids)}
        self.item_id_to_idx = {iid: idx for idx, iid in enumerate(item_ids)}
        self.idx_to_item_id = {idx: iid for idx, iid in enumerate(item_ids)}

        if self.poster_cache_path.exists():
            try:
                with open(self.poster_cache_path, "r", encoding="utf-8") as f:
                    self.poster_cache = json.load(f)
            except Exception:
                self.poster_cache = {}

    def _fetch_single_poster(self, item_id: int) -> Tuple[str, str]:
        key = str(item_id)
        if key in self.poster_cache:
            return key, self.poster_cache[key]

        movie = self.movie_by_id.get(item_id)
        if not movie:
            return key, ""

        # Clean MovieLens title quirks like "Godfather, The (1972)" or "Seven (Se7en) (1995)"
        raw_title = movie["title"]
        year_match = re.search(r"\((\d{4})\)\s*$", raw_title)
        year = year_match.group(1) if year_match else ""
        clean_title = re.sub(r"\s*\(\d{4}\)\s*$", "", raw_title).strip()

        def _fix_article(t: str) -> str:
            for article in (", The", ", A", ", An"):
                if t.endswith(article):
                    return article[2:] + " " + t[: -len(article)]
            return t

        main_title = _fix_article(re.sub(r"\s*\([^)]*\)", "", clean_title).strip())
        alias_match = re.search(r"\(([^)]+)\)", clean_title)
        alias_title = _fix_article(alias_match.group(1).strip()) if alias_match else ""

        candidates = []
        if alias_title:
            candidates.append(f"{alias_title} {year}".strip())
        candidates.append(f"{main_title} {year}".strip())
        if year:
            candidates.append(main_title)
        raw_fixed = _fix_article(clean_title)
        if raw_fixed != main_title:
            candidates.append(f"{raw_fixed} {year}".strip())

        poster_url = ""
        for cand in dict.fromkeys(c for c in candidates if c):
            query = urllib.parse.quote(cand)
            url = f"https://v3.sg.media-imdb.com/suggestion/x/{query}.json"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=4) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    for entry in data.get("d", []):
                        img = entry.get("i", {}).get("imageUrl", "")
                        if img:
                            poster_url = img.replace("._V1_.jpg", "._V1_UX260_.jpg")
                            break
            except Exception:
                pass
            if poster_url:
                break

        return key, poster_url

    def get_posters_batch(self, item_ids: List[int]) -> Dict[str, str]:
        """Fetch and disk-cache poster URLs for a batch of item IDs."""
        missing = [int(iid) for iid in item_ids if str(int(iid)) not in self.poster_cache]
        if missing:
            with ThreadPoolExecutor(max_workers=16) as pool:
                for key, url in pool.map(self._fetch_single_poster, missing):
                    if url:
                        self.poster_cache[key] = url
            try:
                self.artifacts_dir.mkdir(parents=True, exist_ok=True)
                with open(self.poster_cache_path, "w", encoding="utf-8") as f:
                    json.dump(self.poster_cache, f)
            except Exception:
                pass
        return {str(int(iid)): self.poster_cache.get(str(int(iid)), "") for iid in item_ids}

    def _attach_cached_posters(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Attach already-cached poster URLs inline so the UI avoids a second round trip."""
        return [
            {**m, "poster_url": self.poster_cache.get(str(m["item_id"]), "")}
            for m in items
        ]

    def query_movies(
        self,
        search: str = "",
        genre: str = "",
        sort_by: str = "popular",
        limit: int = 40,
        offset: int = 0,
    ) -> Dict[str, Any]:
        q = search.strip().lower()
        g = genre.strip()

        filtered = self.movies
        if q:
            filtered = [m for m in filtered if q in m["title"].lower()]
        if g and g != "All":
            filtered = [m for m in filtered if g in m["genres"]]

        if sort_by == "popular":
            filtered = sorted(filtered, key=lambda m: (-m["rating_count"], -m["mean_rating"]))
        elif sort_by == "top_rated":
            filtered = sorted(
                filtered,
                key=lambda m: (-m["mean_rating"] if m["rating_count"] >= 20 else -1.0, -m["rating_count"]),
            )
        elif sort_by == "title":
            filtered = sorted(filtered, key=lambda m: m["title"].lower())

        total = len(filtered)
        page = self._attach_cached_posters(filtered[offset : offset + limit])
        return {"total": total, "items": page}

    def recommend_for_custom_ratings(
        self,
        ratings_map: Dict[int, float],
        engine: str = "item_knn",
        similarity: str = "adjusted_cosine",
        k: int = 30,
        significance_weighting: bool = True,
        normalization: str = "deviation_from_mean",
        model_size: Optional[int] = None,
        top_n: int = 12,
        genre_filter: str = "",
    ) -> Dict[str, Any]:
        """Compute live Top-N recommendations + explanations for a custom user's ratings."""
        t0 = time.perf_counter()
        assert self.rated_mask is not None
        assert self.rating_matrix is not None
        assert self.item_means is not None
        assert self.item_mean_deviations is not None

        valid_pairs: List[Tuple[int, int, float]] = []
        for raw_id, score in ratings_map.items():
            iid = int(raw_id)
            if iid in self.item_id_to_idx:
                val = float(np.clip(float(score), 1.0, 5.0))
                valid_pairs.append((iid, self.item_id_to_idx[iid], val))

        if not valid_pairs:
            return {"error": "Please rate at least 1 valid movie."}

        rated_indices = np.array([p[1] for p in valid_pairs], dtype=np.int32)
        rated_values = np.array([p[2] for p in valid_pairs], dtype=np.float64)

        num_items = len(self.item_id_to_idx)
        candidate_mask = np.ones(num_items, dtype=bool)
        candidate_mask[rated_indices] = False
        if genre_filter and genre_filter != "All":
            for idx, iid in self.idx_to_item_id.items():
                if genre_filter not in self.movie_by_id[iid]["genres"]:
                    candidate_mask[idx] = False
        candidates = np.flatnonzero(candidate_mask)

        recommendations: List[Dict[str, Any]] = []
        covered_count = 0

        if engine == "bias_from_mean":
            user_mean = float(np.mean(rated_values))
            preds = np.clip(user_mean + self.item_mean_deviations[candidates], 1.0, 5.0)
            covered_count = len(candidates)
            order = np.argsort(-preds, kind="mergesort")[:top_n]
            for pos in order:
                c_idx = int(candidates[pos])
                iid = self.idx_to_item_id[c_idx]
                dev = float(self.item_mean_deviations[c_idx])
                recommendations.append(
                    {
                        **self.movie_by_id[iid],
                        "predicted_rating": round(float(preds[pos]), 3),
                        "explanation": f"Your mean ({user_mean:.2f}) + item bias ({dev:+.2f})",
                        "explain_factors": [
                            {"label": "Your Mean", "value": round(user_mean, 2), "kind": "base"},
                            {"label": "Item Bias", "value": round(dev, 2), "kind": "bias"},
                        ],
                    }
                )

        elif engine == "item_knn":
            sim_key = similarity if similarity in self.item_sim_matrices else "adjusted_cosine"
            S = self.item_sim_matrices[sim_key]
            if model_size is not None and 0 < model_size < num_items:
                S = self._prune_similarity_matrix(S, model_size)

            sim_sub = S[candidates][:, rated_indices]
            valid = sim_sub > 1e-12
            if k is not None and len(rated_indices) > k:
                scores = np.where(valid, sim_sub, -1.0)
                top_idx = np.argpartition(scores, -k, axis=1)[:, -k:]
                sel_sims = np.take_along_axis(sim_sub, top_idx, axis=1)
                sel_valid = np.take_along_axis(valid, top_idx, axis=1)
                sel_sims = np.where(sel_valid, sel_sims, 0.0)
                sel_ratings = rated_values[top_idx]
                num = np.sum(sel_sims * sel_ratings, axis=1)
                den = np.sum(sel_sims, axis=1)
            else:
                sel_sims = np.where(valid, sim_sub, 0.0)
                num = sel_sims @ rated_values
                den = np.sum(sel_sims, axis=1)

            has_nbr = den > 1e-12
            covered_count = int(np.sum(has_nbr))
            preds = np.full(len(candidates), np.nan, dtype=np.float64)
            preds[has_nbr] = np.clip(num[has_nbr] / den[has_nbr], 1.0, 5.0)

            valid_pos = np.flatnonzero(has_nbr)
            order = valid_pos[np.argsort(-preds[valid_pos], kind="mergesort")[:top_n]]
            for pos in order:
                c_idx = int(candidates[pos])
                iid = self.idx_to_item_id[c_idx]
                row_sims = S[c_idx, rated_indices]
                top_contrib = np.argsort(-row_sims)[:3]
                reasons = []
                factors = []
                for r_pos in top_contrib:
                    sim_val = float(row_sims[r_pos])
                    if sim_val > 1e-6:
                        r_iid = self.idx_to_item_id[int(rated_indices[r_pos])]
                        r_title = self.movie_by_id[r_iid]["title"]
                        r_star = rated_values[r_pos]
                        if len(reasons) < 2:
                            reasons.append(f"{r_title} ({r_star:.0f}★, sim={sim_val:.2f})")
                        factors.append(
                            {
                                "item_id": r_iid,
                                "title": r_title,
                                "rating": round(float(r_star), 1),
                                "sim": round(sim_val, 3),
                            }
                        )
                recommendations.append(
                    {
                        **self.movie_by_id[iid],
                        "predicted_rating": round(float(preds[pos]), 3),
                        "explanation": "Similar movies you rated: " + (" · ".join(reasons) if reasons else "—"),
                        "explain_factors": factors,
                    }
                )

        elif engine == "user_knn":
            w_users, n_co = self._compute_live_user_weights(
                rated_indices, rated_values, similarity=similarity, significance=significance_weighting
            )
            preds, covered_count = self._predict_user_knn_for_candidates(
                w_users=w_users,
                rated_values=rated_values,
                candidates=candidates,
                k=k,
                normalization=normalization,
            )
            valid_pos = np.flatnonzero(~np.isnan(preds))
            order = valid_pos[np.argsort(-preds[valid_pos], kind="mergesort")[:top_n]]
            for pos in order:
                c_idx = int(candidates[pos])
                iid = self.idx_to_item_id[c_idx]
                raters_of_c = np.flatnonzero(self.rated_mask[:, c_idx])
                nbr_weights = np.abs(w_users[raters_of_c])
                best_local = raters_of_c[np.argsort(-nbr_weights)[:3]]
                reasons = []
                factors = []
                for u_idx in best_local:
                    w_val = float(w_users[u_idx])
                    if abs(w_val) > 1e-6:
                        uid = self.idx_to_user_id[int(u_idx)]
                        ur = float(self.rating_matrix[u_idx, c_idx])
                        if len(reasons) < 2:
                            reasons.append(f"User #{uid} (w={w_val:+.2f}, n={int(n_co[u_idx])}, {ur:.0f}★)")
                        factors.append(
                            {
                                "user_id": int(uid),
                                "weight": round(w_val, 3),
                                "n_co": int(n_co[u_idx]),
                                "rating": round(ur, 1),
                            }
                        )
                recommendations.append(
                    {
                        **self.movie_by_id[iid],
                        "predicted_rating": round(float(preds[pos]), 3),
                        "explanation": "Nearest neighbors: " + (" · ".join(reasons) if reasons else "—"),
                        "explain_factors": factors,
                    }
                )
        else:
            return {"error": f"Unknown engine: {engine}"}

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        coverage_pct = 100.0 * covered_count / len(candidates) if len(candidates) > 0 else 0.0
        return {
            "recommendations": self._attach_cached_posters(recommendations),
            "num_rated": len(valid_pairs),
            "num_candidates": int(len(candidates)),
            "covered_candidates": int(covered_count),
            "coverage_percent": round(coverage_pct, 2),
            "latency_ms": round(elapsed_ms, 2),
        }

    def _prune_similarity_matrix(self, S: np.ndarray, l_val: int) -> np.ndarray:
        """Keep top-l positive similarities per item row (Experiment S4)."""
        num_items = S.shape[0]
        pruned = np.zeros_like(S)
        for i in range(num_items):
            row = S[i]
            pos_idx = np.flatnonzero(row > 0.0)
            if len(pos_idx) <= l_val:
                pruned[i, pos_idx] = row[pos_idx]
            else:
                top_local = np.argpartition(row[pos_idx], -l_val)[-l_val:]
                chosen = pos_idx[top_local]
                pruned[i, chosen] = row[chosen]
        return pruned

    def _compute_live_user_weights(
        self,
        rated_indices: np.ndarray,
        rated_values: np.ndarray,
        similarity: str = "pearson",
        significance: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute similarity between a live web user and all 943 training users."""
        assert self.rated_mask is not None
        assert self.rating_matrix is not None
        assert self.user_centered is not None

        sub_mask = self.rated_mask[:, rated_indices]
        n_co = sub_mask.sum(axis=1).astype(np.float64)

        if similarity == "cosine":
            sub_ratings = np.where(sub_mask, self.rating_matrix[:, rated_indices], 0.0)
            new_norm = float(np.linalg.norm(rated_values))
            all_norms = np.linalg.norm(np.where(self.rated_mask, self.rating_matrix, 0.0), axis=1)
            denom = new_norm * all_norms
            num = sub_ratings @ rated_values
            w = np.divide(num, denom, out=np.zeros_like(num), where=denom > 1e-12)
        else:
            new_mean = float(np.mean(rated_values))
            new_c = rated_values - new_mean
            u_c = self.user_centered[:, rated_indices]
            num = u_c @ new_c
            sum_sq_u = np.sum(u_c ** 2, axis=1)
            sum_sq_new = np.sum(sub_mask * (new_c[None, :] ** 2), axis=1)
            denom = np.sqrt(sum_sq_u * sum_sq_new)
            valid = (denom > 1e-12) & (n_co >= 2)
            w = np.divide(num, denom, out=np.zeros_like(num), where=valid)
            w = np.clip(w, -1.0, 1.0)

        if significance:
            w = w * (np.minimum(n_co, 50.0) / 50.0)
        return w, n_co

    def _predict_user_knn_for_candidates(
        self,
        w_users: np.ndarray,
        rated_values: np.ndarray,
        candidates: np.ndarray,
        k: int = 30,
        normalization: str = "deviation_from_mean",
    ) -> Tuple[np.ndarray, int]:
        assert self.rated_mask is not None
        assert self.rating_matrix is not None
        assert self.user_centered is not None
        assert self.user_zscore is not None

        if normalization == "none":
            mat = np.where(self.rated_mask, self.rating_matrix, 0.0)
        elif normalization == "z_score":
            mat = self.user_zscore
        else:
            mat = self.user_centered

        new_mean = float(np.mean(rated_values))
        new_std = float(np.std(rated_values, ddof=1)) if len(rated_values) > 1 else 0.0

        preds = np.full(len(candidates), np.nan, dtype=np.float64)
        covered = 0
        for pos, c_idx in enumerate(candidates):
            raters = np.flatnonzero(self.rated_mask[:, c_idx])
            if len(raters) == 0:
                continue
            w = w_users[raters]
            abs_w = np.abs(w)
            valid = abs_w > 1e-12
            if not np.any(valid):
                continue

            if k is not None and len(raters) > k:
                scores = np.where(valid, abs_w, -1.0)
                top_idx = np.argpartition(scores, -k)[-k:]
                sel_w = np.where(valid[top_idx], w[top_idx], 0.0)
                sel_vals = mat[raters[top_idx], c_idx]
            else:
                sel_w = np.where(valid, w, 0.0)
                sel_vals = mat[raters, c_idx]

            abs_sum = float(np.sum(np.abs(sel_w)))
            if abs_sum <= 1e-12:
                continue

            agg = float(np.sum(sel_w * sel_vals) / abs_sum)
            if normalization == "none":
                pred = agg
            elif normalization == "z_score":
                pred = new_mean + new_std * agg
            else:
                pred = new_mean + agg

            preds[pos] = float(np.clip(pred, 1.0, 5.0))
            covered += 1

        return preds, covered

    def inspect_existing_user(
        self,
        user_id: int,
        engine: str = "item_knn",
        similarity: str = "adjusted_cosine",
        k: int = 30,
        significance_weighting: bool = True,
        normalization: str = "deviation_from_mean",
        model_size: Optional[int] = None,
        genre_filter: str = "All",
        top_n: int = 10,
    ) -> Dict[str, Any]:
        """Inspect a real ML-100K user's history and compute live Top-N recommendations."""
        assert self.rated_mask is not None
        assert self.rating_matrix is not None

        if user_id not in self.user_id_to_idx:
            return {"error": f"User #{user_id} not found (must be 1–943)."}

        u_idx = self.user_id_to_idx[user_id]
        rated_indices = np.flatnonzero(self.rated_mask[u_idx])
        ratings_map = {
            self.idx_to_item_id[int(i)]: float(self.rating_matrix[u_idx, i])
            for i in rated_indices
        }

        history = sorted(
            [
                {**self.movie_by_id[iid], "user_rating": rating}
                for iid, rating in ratings_map.items()
            ],
            key=lambda m: (-m["user_rating"], -m["rating_count"]),
        )

        rec_result = self.recommend_for_custom_ratings(
            ratings_map=ratings_map,
            engine=engine,
            similarity=similarity,
            k=k,
            significance_weighting=significance_weighting,
            normalization=normalization,
            model_size=model_size,
            genre_filter=genre_filter,
            top_n=top_n,
        )
        return {
            "user_id": user_id,
            "total_rated": len(history),
            "user_mean": round(float(np.mean(list(ratings_map.values()))), 2),
            "history": self._attach_cached_posters(history[:25]),
            **rec_result,
        }

    def get_movie_detail(self, item_id: int, top_similar: int = 6) -> Dict[str, Any]:
        """Return movie metadata plus top-N most similar films via adjusted cosine."""
        if item_id not in self.item_id_to_idx or item_id not in self.movie_by_id:
            return {"error": f"Movie #{item_id} not found."}

        movie = {
            **self.movie_by_id[item_id],
            "poster_url": self.poster_cache.get(str(item_id), ""),
        }
        idx = self.item_id_to_idx[item_id]
        S = self.item_sim_matrices.get("adjusted_cosine")
        similar: List[Dict[str, Any]] = []
        if S is not None:
            row = S[idx].copy()
            row[idx] = -1.0
            order = np.argsort(-row, kind="mergesort")[:top_similar]
            for s_idx in order:
                sim_val = float(row[s_idx])
                if sim_val <= 1e-6:
                    continue
                s_iid = self.idx_to_item_id[int(s_idx)]
                similar.append(
                    {
                        **self.movie_by_id[s_iid],
                        "similarity": round(sim_val, 3),
                        "poster_url": self.poster_cache.get(str(s_iid), ""),
                    }
                )
        return {"movie": movie, "similar": similar}

    def load_benchmarks(self) -> Dict[str, Any]:
        """Load dataset summary and all CSV tables from `results/`."""
        out: Dict[str, Any] = {"tables": {}, "summary": {}}
        summary_file = self.results_dir / "dataset_summary.json"
        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as f:
                out["summary"] = json.load(f)

        for csv_path in sorted(self.results_dir.glob("*.csv")):
            df = pd.read_csv(csv_path, keep_default_na=False)
            records = []
            for row in df.to_dict(orient="records"):
                clean_row = {
                    k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                    for k, v in row.items()
                }
                records.append(clean_row)
            out["tables"][csv_path.stem] = records
        return out


app = Flask(__name__)

service = RecommenderWebService(
    data_dir=BASE_DIR / "data",
    artifacts_dir=BASE_DIR / "artifacts",
    results_dir=BASE_DIR / "results",
)


@app.route("/")
def index():
    """Serve the main web UI."""
    return send_file(UI_DIR / "index.html")


@app.route("/style.css")
def serve_css():
    """Serve root stylesheet."""
    return send_file(UI_DIR / "style.css", mimetype="text/css")


@app.route("/script.js")
def serve_js():
    """Serve root JavaScript bundle."""
    return send_file(UI_DIR / "script.js", mimetype="application/javascript")


@app.route("/figures/<path:filename>")
def serve_figure(filename: str):
    """Serve pre-generated experiment figures from `figures/`."""
    return send_from_directory(BASE_DIR / "figures", filename)


@app.route("/api/genres", methods=["GET"])
def api_genres():
    genres = [g for g in GENRE_NAMES if g != "unknown"]
    return jsonify({"genres": ["All", *genres]})


@app.route("/api/movies", methods=["GET"])
def api_movies():
    search = request.args.get("search", "", type=str)
    genre = request.args.get("genre", "All", type=str)
    sort_by = request.args.get("sort", "popular", type=str)
    limit = request.args.get("limit", 36, type=int)
    offset = request.args.get("offset", 0, type=int)
    result = service.query_movies(
        search=search,
        genre=genre,
        sort_by=sort_by,
        limit=min(max(limit, 1), 100),
        offset=max(offset, 0),
    )
    return jsonify(result)


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    payload = request.get_json(silent=True) or {}
    ratings = payload.get("ratings", {})
    if not isinstance(ratings, dict) or len(ratings) == 0:
        return jsonify({"error": "Please rate at least 1 movie."}), 400

    model_size_raw = payload.get("model_size")
    model_size = int(model_size_raw) if model_size_raw not in (None, "", "all", 0) else None

    result = service.recommend_for_custom_ratings(
        ratings_map=ratings,
        engine=str(payload.get("engine", "item_knn")),
        similarity=str(payload.get("similarity", "adjusted_cosine")),
        k=int(payload.get("k", 30)),
        significance_weighting=bool(payload.get("significance_weighting", True)),
        normalization=str(payload.get("normalization", "deviation_from_mean")),
        model_size=model_size,
        top_n=int(payload.get("top_n", 12)),
        genre_filter=str(payload.get("genre_filter", "All")),
    )
    status = 400 if "error" in result else 200
    return jsonify(result), status


@app.route("/api/user/<int:user_id>", methods=["GET"])
def api_inspect_user(user_id: int):
    engine = request.args.get("engine", "item_knn", type=str)
    similarity = request.args.get("similarity", "adjusted_cosine", type=str)
    k = request.args.get("k", 30, type=int)
    sig_raw = request.args.get("sig", "1", type=str)
    sig = sig_raw.lower() in ("1", "true", "yes")
    normalization = request.args.get("normalization", "deviation_from_mean", type=str)
    ms_raw = request.args.get("model_size", "", type=str)
    model_size = int(ms_raw) if ms_raw.isdigit() and int(ms_raw) > 0 else None
    genre_filter = request.args.get("genre", "All", type=str)
    top_n = request.args.get("top_n", 10, type=int)
    result = service.inspect_existing_user(
        user_id=user_id,
        engine=engine,
        similarity=similarity,
        k=k,
        significance_weighting=sig,
        normalization=normalization,
        model_size=model_size,
        genre_filter=genre_filter,
        top_n=top_n,
    )
    status = 404 if "error" in result else 200
    return jsonify(result), status


@app.route("/api/benchmarks", methods=["GET"])
def api_benchmarks():
    return jsonify(service.load_benchmarks())


@app.route("/api/movie/<int:item_id>", methods=["GET"])
def api_movie_detail(item_id: int):
    result = service.get_movie_detail(item_id=item_id)
    status = 404 if "error" in result else 200
    return jsonify(result), status


@app.route("/api/posters", methods=["POST"])
def api_posters():
    payload = request.get_json(silent=True) or {}
    ids = payload.get("item_ids", [])
    if not isinstance(ids, list):
        return jsonify({}), 400
    return jsonify(service.get_posters_batch([int(x) for x in ids[:48]]))


def main() -> None:
    service.ensure_ready()
    host = os.environ.get("CF_HOST", "127.0.0.1")
    port = int(os.environ.get("CF_PORT", "8000"))
    url = f"http://{host}:{port}"
    print(f"\n[Web] MovieLens-100K Recommender running at {url}")
    print("[Web] Press Ctrl+C to stop.\n")
    if os.environ.get("CF_NO_BROWSER") != "1":
        webbrowser.open(url)
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
