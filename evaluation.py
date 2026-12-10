"""
Stage 7: Evaluation Harness (MAE, RMSE, Coverage, and Multi-Seed Aggregation).

Computes Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and
Prediction Coverage (%) strictly over covered predictions (never treating
unpredictable pairs as 0 error). Supports running any model factory across
multiple random seeds (default: [1, 2, 3]) and reporting mean and spread.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from data_pipeline import (
    build_id_mappings,
    build_zero_indexed_rating_matrix,
    create_random_train_test_split,
)


@dataclass
class EvaluationMetricsResult:
    """Evaluation metrics for a single train/test split."""

    mae: float
    rmse: float
    coverage_percent: float
    num_evaluated: int
    num_total_test: int


def evaluate_recommender_predictions(
    true_ratings: np.ndarray,
    predicted_ratings: np.ndarray,
) -> EvaluationMetricsResult:
    """
    Compute MAE, RMSE, and Coverage (%) for a vector of predictions.

    Missing predictions (`np.nan`) are excluded from MAE/RMSE and reduce Coverage.
    """
    total_count = int(len(true_ratings))
    covered_mask = ~np.isnan(predicted_ratings)
    covered_count = int(np.sum(covered_mask))
    coverage_pct = 100.0 * covered_count / total_count if total_count > 0 else 0.0

    if covered_count == 0:
        return EvaluationMetricsResult(
            mae=float("nan"),
            rmse=float("nan"),
            coverage_percent=0.0,
            num_evaluated=0,
            num_total_test=total_count,
        )

    errors = predicted_ratings[covered_mask] - true_ratings[covered_mask]
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return EvaluationMetricsResult(
        mae=mae,
        rmse=rmse,
        coverage_percent=coverage_pct,
        num_evaluated=covered_count,
        num_total_test=total_count,
    )


def evaluate_model_across_seeds(
    ratings_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    model_factory: Callable[[], object],
    training_fraction: float = 0.8,
    seeds: Sequence[int] = (1, 2, 3),
    precomputed_splits: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> Dict[str, float]:
    """
    Fit and evaluate a recommender built by `model_factory()` across multiple seeds.

    Parameters
    ----------
    ratings_df : pd.DataFrame
        Cleaned MovieLens-100K ratings DataFrame.
    num_users : int
        Total user count (943).
    num_items : int
        Total item count (1682).
    model_factory : Callable[[], object]
        Zero-argument callable returning a fresh unfitted recommender with `.fit()`
        and `.predict_batch(user_indices, item_indices)`.
    training_fraction : float
        Fraction `x` of ratings in the training split.
    seeds : Sequence[int]
        Random seeds (default (1, 2, 3)).
    precomputed_splits : dict, optional
        Optional cache mapping `(training_fraction, seed)` to
        `(train_matrix, test_users, test_items, test_ratings)`.

    Returns
    -------
    dict
        Aggregated statistics: `mae_mean`, `mae_std`, `rmse_mean`, `rmse_std`,
        `coverage_mean`, `coverage_std`.
    """
    maes: List[float] = []
    rmses: List[float] = []
    coverages: List[float] = []

    user_id_to_idx, item_id_to_idx = build_id_mappings(ratings_df)

    for seed in seeds:
        key = (training_fraction, seed)
        if precomputed_splits is not None and key in precomputed_splits:
            train_matrix, test_u, test_i, test_r = precomputed_splits[key]
        else:
            train_df, test_df = create_random_train_test_split(
                ratings_df, training_fraction=training_fraction, random_seed=seed
            )
            train_matrix = build_zero_indexed_rating_matrix(
                train_df,
                num_users=num_users,
                num_items=num_items,
                user_id_to_idx=user_id_to_idx,
                item_id_to_idx=item_id_to_idx,
            )
            test_u = test_df["user_id"].map(user_id_to_idx).to_numpy(dtype=np.int32)
            test_i = test_df["item_id"].map(item_id_to_idx).to_numpy(dtype=np.int32)
            test_r = test_df["rating"].to_numpy(dtype=np.float64)
            if precomputed_splits is not None:
                precomputed_splits[key] = (train_matrix, test_u, test_i, test_r)

        model = model_factory()
        model.fit(train_matrix)
        preds = model.predict_batch(test_u, test_i)
        metrics = evaluate_recommender_predictions(test_r, preds)

        maes.append(metrics.mae)
        rmses.append(metrics.rmse)
        coverages.append(metrics.coverage_percent)

    return {
        "mae_mean": float(np.nanmean(maes)),
        "mae_std": float(np.nanstd(maes, ddof=0)),
        "rmse_mean": float(np.nanmean(rmses)),
        "rmse_std": float(np.nanstd(rmses, ddof=0)),
        "coverage_mean": float(np.mean(coverages)),
        "coverage_std": float(np.std(coverages, ddof=0)),
    }
