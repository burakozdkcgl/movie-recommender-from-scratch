"""Unit tests for Item-Based kNN (`src/item_knn.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from item_knn import ItemBasedCollaborativeFilteringEngine


def test_item_adjusted_cosine_full_vs_corated_and_positive_clipping() -> None:
    # User 0: [5, 1, 5], mean = 11/3
    # User 1: [4, 2, nan], mean = 3.0
    mat = np.array(
        [
            [5.0, 1.0, 5.0],
            [4.0, 2.0, np.nan],
        ],
        dtype=np.float64,
    )
    eng_full = ItemBasedCollaborativeFilteringEngine(
        similarity_kind="adjusted_cosine", adjusted_cosine_norm="full"
    ).fit(mat)
    eng_corated = ItemBasedCollaborativeFilteringEngine(
        similarity_kind="adjusted_cosine", adjusted_cosine_norm="corated"
    ).fit(mat)

    assert eng_full.similarity_matrix_ is not None
    assert eng_corated.similarity_matrix_ is not None

    # Diagonal is 0 and negative similarities are zeroed out
    np.testing.assert_allclose(np.diag(eng_full.similarity_matrix_), 0.0)
    assert np.all(eng_full.similarity_matrix_ >= 0.0)

    # Item 0 and Item 1 move in opposite directions -> negative similarity -> clipped to 0
    assert eng_full.similarity_matrix_[0, 1] == pytest.approx(0.0)
    # Item 0 and Item 2 share only 1 co-rated user (User 0):
    # - full norm gives positive similarity
    # - corated norm requires >= 2 co-rated users -> 0.0
    assert eng_full.similarity_matrix_[0, 2] > 0.0
    assert eng_corated.similarity_matrix_[0, 2] == pytest.approx(0.0)


def test_item_cosine_and_pearson_similarities(sample_rating_matrix: np.ndarray) -> None:
    for sim_kind in ("cosine", "pearson"):
        eng = ItemBasedCollaborativeFilteringEngine(similarity_kind=sim_kind).fit(
            sample_rating_matrix
        )
        assert eng.similarity_matrix_ is not None
        S = eng.similarity_matrix_
        np.testing.assert_allclose(np.diag(S), 0.0)
        assert np.all((S >= 0.0) & (S <= 1.0))


def test_item_model_size_pruning_caps_nonzero_neighbors(
    sample_rating_matrix: np.ndarray,
) -> None:
    eng_all = ItemBasedCollaborativeFilteringEngine(
        similarity_kind="cosine", model_size=None
    ).fit(sample_rating_matrix)
    eng_l1 = ItemBasedCollaborativeFilteringEngine(
        similarity_kind="cosine", model_size=1
    ).fit(sample_rating_matrix)

    assert eng_all.similarity_matrix_ is not None
    assert eng_l1.similarity_matrix_ is not None

    nonzero_per_row = (eng_l1.similarity_matrix_ > 0.0).sum(axis=1)
    assert np.all(nonzero_per_row <= 1)


def test_item_predict_batch_and_unpredictable_nan(sample_rating_matrix: np.ndarray) -> None:
    eng = ItemBasedCollaborativeFilteringEngine(
        similarity_kind="adjusted_cosine", neighbourhood_size=2
    ).fit(sample_rating_matrix)
    preds = eng.predict_batch(np.array([0, 3]), np.array([2, 0]))
    assert np.all(np.isfinite(preds))
    assert np.all((preds >= 1.0) & (preds <= 5.0))

    # Cold-start item with no ratings has 0 similarity with all items -> prediction is np.nan
    cold_mat = np.column_stack([sample_rating_matrix, np.full(4, np.nan)])
    eng_cold = ItemBasedCollaborativeFilteringEngine().fit(cold_mat)
    cold_pred = eng_cold.predict_batch(np.array([0]), np.array([5]))
    assert np.isnan(cold_pred[0])


def test_item_recommend_top_n_excludes_rated_items(sample_rating_matrix: np.ndarray) -> None:
    eng = ItemBasedCollaborativeFilteringEngine(similarity_kind="cosine").fit(
        sample_rating_matrix
    )
    recs = eng.recommend_top_n_for_user(user_index=0, top_n=5)
    rec_items = [item_idx for item_idx, _ in recs]
    assert set(rec_items).issubset({2, 4})
    scores = [score for _, score in recs]
    assert scores == sorted(scores, reverse=True)


def test_item_knn_validation_and_runtime_errors() -> None:
    with pytest.raises(ValueError, match="neighbourhood_size"):
        ItemBasedCollaborativeFilteringEngine(neighbourhood_size=0)
    with pytest.raises(ValueError, match="model_size"):
        ItemBasedCollaborativeFilteringEngine(model_size=0)

    eng = ItemBasedCollaborativeFilteringEngine()
    with pytest.raises(RuntimeError, match="fitted"):
        eng.predict_batch(np.array([0]), np.array([0]))
    with pytest.raises(RuntimeError, match="fitted"):
        eng.recommend_top_n_for_user(0)
    with pytest.raises(ValueError, match="no ratings"):
        eng.fit(np.full((2, 2), np.nan))
