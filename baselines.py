"""
Non-Personalized Baseline Recommenders (Experiment H5 & S3).

Implements the three non-personalized baselines specified in Herlocker et al. (1999)
and the project specification:
1. Global Mean: predicts the overall training mean `mu` for every (user, item).
2. Item Mean: predicts item `i`'s average training rating (falling back to global mean).
3. Bias-from-Mean (Herlocker et al. 1999): predicts active user `a`'s mean rating
   plus the average deviation of item `i` from each rater's own mean rating:
       r_hat(a, i) = r_bar_a + (1 / |U_i|) * sum_{u in U_i} (r_{u,i} - r_bar_u)
"""

from __future__ import annotations

from typing import Literal

import numpy as np


BaselineStrategy = Literal["global_mean", "item_mean", "bias_from_mean"]


class NonPersonalizedBaselineRecommender:
    """
    Baseline rating predictor supporting global mean, item mean, and bias-from-mean.

    All statistics are computed strictly from the training rating matrix (no test leakage).
    """

    def __init__(self, strategy: BaselineStrategy = "bias_from_mean") -> None:
        """
        Initialize the baseline recommender.

        Parameters
        ----------
        strategy : {'global_mean', 'item_mean', 'bias_from_mean'}
            Which non-personalized prediction formula to apply.
        """
        if strategy not in ("global_mean", "item_mean", "bias_from_mean"):
            raise ValueError(f"Unsupported baseline strategy: {strategy}")
        self.strategy: BaselineStrategy = strategy
        self.global_mean_: float = 0.0
        self.user_means_: np.ndarray | None = None
        self.item_means_: np.ndarray | None = None
        self.item_mean_deviations_: np.ndarray | None = None

    def fit(self, train_rating_matrix: np.ndarray) -> "NonPersonalizedBaselineRecommender":
        """
        Compute training-set user means, item means, and item-level user deviations.

        Parameters
        ----------
        train_rating_matrix : np.ndarray
            Matrix of shape (num_users, num_items) with `np.nan` for unrated cells.

        Returns
        -------
        self : NonPersonalizedBaselineRecommender
        """
        rated_mask = ~np.isnan(train_rating_matrix)
        if not np.any(rated_mask):
            raise ValueError("Training rating matrix contains no ratings.")
        self.global_mean_ = float(np.nanmean(train_rating_matrix))

        num_users, num_items = train_rating_matrix.shape

        # Compute per-user means; users with zero training ratings fall back to global mean.
        user_counts = rated_mask.sum(axis=1)
        user_sums = np.nansum(train_rating_matrix, axis=1)
        self.user_means_ = np.where(
            user_counts > 0,
            user_sums / np.maximum(user_counts, 1),
            self.global_mean_,
        )

        # Compute per-item means; items with zero training ratings fall back to global mean.
        item_counts = rated_mask.sum(axis=0)
        item_sums = np.nansum(train_rating_matrix, axis=0)
        self.item_means_ = np.where(
            item_counts > 0,
            item_sums / np.maximum(item_counts, 1),
            self.global_mean_,
        )

        # Herlocker's Bias-from-Mean: average of (r_{u,i} - r_bar_u) over all raters u of item i.
        centered_ratings = train_rating_matrix - self.user_means_[:, np.newaxis]
        item_dev_sums = np.nansum(centered_ratings, axis=0)
        self.item_mean_deviations_ = np.where(
            item_counts > 0,
            item_dev_sums / np.maximum(item_counts, 1),
            0.0,
        )
        return self

    def predict_batch(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
        clip_to_valid_range: bool = True,
    ) -> np.ndarray:
        """
        Predict ratings for a batch of zero-indexed (user, item) pairs.

        Parameters
        ----------
        user_indices : np.ndarray
            1D integer array of 0-based user indices.
        item_indices : np.ndarray
            1D integer array of 0-based item indices.
        clip_to_valid_range : bool
            Whether to clip predicted ratings to MovieLens bounds [1.0, 5.0].

        Returns
        -------
        np.ndarray
            1D float64 array of predicted ratings (always 100% coverage via fallbacks).
        """
        if self.user_means_ is None or self.item_means_ is None or self.item_mean_deviations_ is None:
            raise RuntimeError("Baseline model must be fitted before calling predict_batch.")

        if self.strategy == "global_mean":
            predictions = np.full(len(user_indices), self.global_mean_, dtype=np.float64)
        elif self.strategy == "item_mean":
            predictions = self.item_means_[item_indices].astype(np.float64, copy=True)
        elif self.strategy == "bias_from_mean":
            predictions = (
                self.user_means_[user_indices] + self.item_mean_deviations_[item_indices]
            ).astype(np.float64)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        if clip_to_valid_range:
            predictions = np.clip(predictions, 1.0, 5.0)
        return predictions
