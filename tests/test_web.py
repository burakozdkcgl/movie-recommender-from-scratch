"""Unit tests for the Flask web service and REST API (`web.py`)."""

from __future__ import annotations

import numpy as np
import pytest

import web
from baselines import NonPersonalizedBaselineRecommender
from item_knn import ItemBasedCollaborativeFilteringEngine
from user_knn import UserBasedCollaborativeFilteringEngine


@pytest.fixture
def patched_web_client(sample_rating_matrix: np.ndarray, monkeypatch: pytest.MonkeyPatch):
    """Build an isolated in-memory RecommenderWebService and bind it to `web.service`."""
    svc = web.RecommenderWebService()
    movies = [
        {
            "item_id": 10,
            "title": "Alpha (1995)",
            "release_date": "01-Jan-1995",
            "year": "1995",
            "genres": ["Action", "Sci-Fi"],
            "rating_count": 30,
            "mean_rating": 4.2,
        },
        {
            "item_id": 20,
            "title": "Beta (1996)",
            "release_date": "01-Jan-1996",
            "year": "1996",
            "genres": ["Drama"],
            "rating_count": 25,
            "mean_rating": 2.7,
        },
        {
            "item_id": 30,
            "title": "Gamma (1997)",
            "release_date": "01-Jan-1997",
            "year": "1997",
            "genres": ["Comedy"],
            "rating_count": 10,
            "mean_rating": 3.0,
        },
        {
            "item_id": 40,
            "title": "Delta (1998)",
            "release_date": "01-Jan-1998",
            "year": "1998",
            "genres": ["Action"],
            "rating_count": 22,
            "mean_rating": 3.5,
        },
        {
            "item_id": 50,
            "title": "Epsilon (1999)",
            "release_date": "01-Jan-1999",
            "year": "1999",
            "genres": ["Drama", "Romance"],
            "rating_count": 40,
            "mean_rating": 4.0,
        },
    ]
    svc.movies = movies
    svc.movie_by_id = {m["item_id"]: m for m in movies}
    user_ids = [1, 2, 3, 4]
    item_ids = [10, 20, 30, 40, 50]
    svc.user_id_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    svc.idx_to_user_id = {i: uid for i, uid in enumerate(user_ids)}
    svc.item_id_to_idx = {iid: i for i, iid in enumerate(item_ids)}
    svc.idx_to_item_id = {i: iid for i, iid in enumerate(item_ids)}

    u_dev = UserBasedCollaborativeFilteringEngine(normalization="deviation_from_mean").fit(
        sample_rating_matrix
    )
    u_z = UserBasedCollaborativeFilteringEngine(normalization="z_score").fit(sample_rating_matrix)
    base = NonPersonalizedBaselineRecommender("bias_from_mean").fit(sample_rating_matrix)

    svc.rating_matrix = sample_rating_matrix.copy()
    svc.rated_mask = u_dev.rated_mask_
    svc.user_means = u_dev.user_means_
    svc.user_stds = u_dev.user_stds_
    svc.user_centered = u_dev.normalized_matrix_
    svc.user_zscore = u_z.normalized_matrix_
    svc.global_mean = base.global_mean_
    svc.item_means = base.item_means_
    svc.item_mean_deviations = base.item_mean_deviations_

    for sim_kind in ("adjusted_cosine", "cosine", "pearson"):
        eng = ItemBasedCollaborativeFilteringEngine(similarity_kind=sim_kind).fit(
            sample_rating_matrix
        )
        assert eng.similarity_matrix_ is not None
        svc.item_sim_matrices[sim_kind] = eng.similarity_matrix_

    monkeypatch.setattr(web, "service", svc)
    return web.app.test_client()


def test_api_genres_and_movies_filtering(patched_web_client) -> None:
    resp_genres = patched_web_client.get("/api/genres")
    assert resp_genres.status_code == 200
    assert resp_genres.get_json()["genres"][0] == "All"

    resp_movies = patched_web_client.get("/api/movies?genre=Action&sort=title")
    assert resp_movies.status_code == 200
    data = resp_movies.get_json()
    assert data["total"] == 2
    assert [m["title"] for m in data["items"]] == ["Alpha (1995)", "Delta (1998)"]

    resp_search = patched_web_client.get("/api/movies?search=gamma")
    assert resp_search.status_code == 200
    assert resp_search.get_json()["total"] == 1


@pytest.mark.parametrize("engine", ["item_knn", "user_knn", "bias_from_mean"])
def test_api_recommend_all_engines(patched_web_client, engine: str) -> None:
    resp = patched_web_client.post(
        "/api/recommend",
        json={
            "ratings": {"10": 5, "20": 2},
            "engine": engine,
            "k": 2,
            "top_n": 3,
        },
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["num_rated"] == 2
    assert body["num_candidates"] == 3
    assert "recommendations" in body
    for rec in body["recommendations"]:
        assert rec["item_id"] not in (10, 20)
        assert 1.0 <= rec["predicted_rating"] <= 5.0
        assert "explanation" in rec


def test_api_recommend_validation_errors(patched_web_client) -> None:
    resp_empty = patched_web_client.post("/api/recommend", json={"ratings": {}})
    assert resp_empty.status_code == 400

    resp_bad_engine = patched_web_client.post(
        "/api/recommend", json={"ratings": {"10": 4}, "engine": "bad_engine"}
    )
    assert resp_bad_engine.status_code == 400


def test_api_inspect_user_and_movie_detail(patched_web_client) -> None:
    resp_u = patched_web_client.get("/api/user/1?engine=item_knn")
    assert resp_u.status_code == 200
    u_data = resp_u.get_json()
    assert u_data["user_id"] == 1
    assert u_data["total_rated"] == 3

    resp_u_404 = patched_web_client.get("/api/user/9999")
    assert resp_u_404.status_code == 404

    resp_m = patched_web_client.get("/api/movie/10")
    assert resp_m.status_code == 200
    assert resp_m.get_json()["movie"]["item_id"] == 10

    resp_m_404 = patched_web_client.get("/api/movie/9999")
    assert resp_m_404.status_code == 404
