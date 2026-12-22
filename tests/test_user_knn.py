"""Unit tests for User-Based kNN (`src/user_knn.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from user_knn import UserBasedCollaborativeFilteringEngine, _compute_average_ranks_1d


def test_compute_average_ranks_with_ties() -> None:
    vals = np.array([10.0, 20.0, 20.0, 30.0])
    ranks = _compute_average_ranks_1d(vals)
    np.testing.assert_allclose(ranks, [1.0, 2.5, 2.5, 4.0])
    assert len(_compute_average_ranks_1d(np.array([]))) == 0


def test_user_pearson_similarity_and_significance_weighting(
    sample_rating_matrix: np.ndarray,
) -> None:
    eng_none = UserBasedCollaborativeFilteringEngine(
        similarity_kind="pearson", significance_weighting="none"
    ).fit(sample_rating_matrix)
    eng_sig = UserBasedCollaborativeFilteringEngine(
        similarity_kind="pearson", significance_weighting="n_over_50"
    ).fit(sample_rating_matrix)

    assert eng_none.similarity_matrix_ is not None
    assert eng_sig.similarity_matrix_ is not None
    assert eng_none.corated_counts_ is not None

    W = eng_none.similarity_matrix_
    # Diagonal must be 0, matrix must be symmetric and bounded in [-1, 1]
    np.testing.assert_allclose(np.diag(W), 0.0)
    np.testing.assert_allclose(W, W.T)
    assert np.all((W >= -1.0) & (W <= 1.0))

    # Verify (user 0, user 1) co-rated items = {0, 3}, n_co = 2
    # u0 mean = 3.0 -> centered on {0,3}: [+2, -2]
    # u1 mean = 3.0 -> centered on {0,3}: [+1, -2]
    # num = 2*1 + (-2)*(-2) = 6; den = sqrt(8 * 5) = sqrt(40)
    expected_w01 = 6.0 / np.sqrt(40.0)
    assert W[0, 1] == pytest.approx(expected_w01)
    assert eng_sig.similarity_matrix_[0, 1] == pytest.approx(expected_w01 * (2.0 / 50.0))


def test_user_pearson_requires_at_least_two_corated_items() -> None:
    # Users 0 and 1 share only item 0 -> similarity must be 0.0
    mat = np.array(
        [
            [5.0, 3.0, np.nan],
            [4.0, np.nan, 2.0],
        ],
        dtype=np.float64,
    )
    eng = UserBasedCollaborativeFilteringEngine(
        similarity_kind="pearson", significance_weighting="none"
    ).fit(mat)
    assert eng.similarity_matrix_ is not None
    assert eng.similarity_matrix_[0, 1] == pytest.approx(0.0)


def test_user_spearman_vectorized_and_fallback_paths() -> None:
    # Small discrete ratings -> vectorized path (<= 32 unique values)
    mat_small = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0, 5.0],
            [5.0, 4.0, 3.0, 2.0],
        ],
        dtype=np.float64,
    )
    eng_vec = UserBasedCollaborativeFilteringEngine(
        similarity_kind="spearman", significance_weighting="none"
    ).fit(mat_small)
    assert eng_vec.similarity_matrix_ is not None
    assert eng_vec.similarity_matrix_[0, 1] == pytest.approx(1.0)
    assert eng_vec.similarity_matrix_[0, 2] == pytest.approx(-1.0)

    # > 32 unique values -> triggers exact 1D fallback loop
    rng = np.random.default_rng(7)
    mat_many = rng.uniform(1.0, 5.0, size=(3, 40))
    mat_many[1] = mat_many[0] * 2.0 + 1.0  # strictly monotonic increasing
    eng_fb = UserBasedCollaborativeFilteringEngine(
        similarity_kind="spearman", significance_weighting="none"
    ).fit(mat_many)
    assert eng_fb.similarity_matrix_ is not None
    assert eng_fb.similarity_matrix_[0, 1] == pytest.approx(1.0)


def test_user_cosine_similarity(sample_rating_matrix: np.ndarray) -> None:
    eng = UserBasedCollaborativeFilteringEngine(
        similarity_kind="cosine", significance_weighting="none"
    ).fit(sample_rating_matrix)
    assert eng.similarity_matrix_ is not None
    # User 0: [5, 3, 0, 1, 0], User 1: [4, 0, 2, 1, 5]
    # dot = 20 + 1 = 21; norms = sqrt(35), sqrt(46)
    expected = 21.0 / (np.sqrt(35.0) * np.sqrt(46.0))
    assert eng.similarity_matrix_[0, 1] == pytest.approx(expected)


def test_user_normalization_modes_and_zero_variance_guard() -> None:
    # User 2 is a constant rater ([3, 3, 3]) -> user_std == 0, z_score row must be 0
    mat = np.array(
        [
            [5.0, 1.0, np.nan],
            [4.0, 2.0, 5.0],
            [3.0, 3.0, 3.0],
        ],
        dtype=np.float64,
    )

    for norm in ("none", "deviation_from_mean", "z_score"):
        eng = UserBasedCollaborativeFilteringEngine(
            similarity_kind="cosine",
            significance_weighting="none",
            normalization=norm,
        ).fit(mat)
        preds = eng.predict_batch(np.array([0]), np.array([2]))
        assert np.isfinite(preds[0])
        assert 1.0 <= preds[0] <= 5.0

    eng_z = UserBasedCollaborativeFilteringEngine(normalization="z_score").fit(mat)
    assert eng_z.normalized_matrix_ is not None
    np.testing.assert_allclose(eng_z.normalized_matrix_[2], 0.0)


def test_user_threshold_selection_reduces_coverage(sample_rating_matrix: np.ndarray) -> None:
    eng_high_tau = UserBasedCollaborativeFilteringEngine(
        similarity_kind="pearson",
        significance_weighting="n_over_50",
        neighbour_selection="threshold",
        similarity_threshold=0.9,
    ).fit(sample_rating_matrix)
    preds = eng_high_tau.predict_batch(np.array([0, 3]), np.array([2, 0]))
    assert np.all(np.isnan(preds))


def test_user_recommend_top_n_excludes_rated_items(sample_rating_matrix: np.ndarray) -> None:
    eng = UserBasedCollaborativeFilteringEngine(
        significance_weighting="none", neighbourhood_size=None
    ).fit(sample_rating_matrix)
    recs = eng.recommend_top_n_for_user(user_index=0, top_n=5)
    # User 0 already rated items 0, 1, 3 -> only items 2 and 4 can be recommended
    rec_items = [item_idx for item_idx, _ in recs]
    assert set(rec_items).issubset({2, 4})
    scores = [score for _, score in recs]
    assert scores == sorted(scores, reverse=True)


def test_user_knn_validation_and_runtime_errors() -> None:
    with pytest.raises(ValueError, match="neighbourhood_size"):
        UserBasedCollaborativeFilteringEngine(neighbourhood_size=0)

    eng = UserBasedCollaborativeFilteringEngine()
    with pytest.raises(RuntimeError, match="fitted"):
        eng.predict_batch(np.array([0]), np.array([0]))
    with pytest.raises(RuntimeError, match="fitted"):
        eng.recommend_top_n_for_user(0)
    with pytest.raises(ValueError, match="no ratings"):
        eng.fit(np.full((2, 2), np.nan))
