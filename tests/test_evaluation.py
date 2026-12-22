"""Unit tests for Stage 7 evaluation harness (`src/evaluation.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from baselines import NonPersonalizedBaselineRecommender
from evaluation import evaluate_model_across_seeds, evaluate_recommender_predictions


def test_evaluate_predictions_excludes_nans_and_computes_coverage() -> None:
    true_r = np.array([4.0, 2.0, 5.0, 3.0])
    pred_r = np.array([3.0, 4.0, np.nan, np.nan])

    res = evaluate_recommender_predictions(true_r, pred_r)

    # Covered errors: |3-4|=1, |4-2|=2 -> MAE = 1.5, RMSE = sqrt((1 + 4)/2) = sqrt(2.5)
    assert res.num_evaluated == 2
    assert res.num_total_test == 4
    assert res.coverage_percent == pytest.approx(50.0)
    assert res.mae == pytest.approx(1.5)
    assert res.rmse == pytest.approx(np.sqrt(2.5))


def test_evaluate_predictions_zero_coverage_returns_nan_errors() -> None:
    true_r = np.array([1.0, 2.0, 3.0])
    pred_r = np.array([np.nan, np.nan, np.nan])

    res = evaluate_recommender_predictions(true_r, pred_r)

    assert res.num_evaluated == 0
    assert res.coverage_percent == pytest.approx(0.0)
    assert np.isnan(res.mae)
    assert np.isnan(res.rmse)


def test_evaluate_model_across_seeds_uses_split_cache(
    sample_ratings_df: pd.DataFrame,
) -> None:
    split_cache: dict = {}
    num_users = sample_ratings_df["user_id"].nunique()
    num_items = sample_ratings_df["item_id"].nunique()

    stats = evaluate_model_across_seeds(
        ratings_df=sample_ratings_df,
        num_users=num_users,
        num_items=num_items,
        model_factory=lambda: NonPersonalizedBaselineRecommender("bias_from_mean"),
        training_fraction=0.8,
        seeds=(1, 2, 3),
        precomputed_splits=split_cache,
    )

    assert len(split_cache) == 3
    assert stats["coverage_mean"] == pytest.approx(100.0)
    assert stats["mae_mean"] > 0.0
    assert stats["rmse_mean"] >= stats["mae_mean"]
