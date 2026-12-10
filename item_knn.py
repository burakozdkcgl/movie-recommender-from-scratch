"""
Item-Based kNN Collaborative Filtering Engine (Sarwar et al., WWW 2001).

Implements the item-based collaborative filtering algorithm of Sarwar et al. (2001)
in pure NumPy:
1. Item-Item Similarity Computation:
   - `adjusted_cosine`: subtracts each user's mean rating before computing cosine
   - `cosine`: pure vector cosine over raw ratings
   - `pearson`: co-rated Pearson correlation subtracting each item's mean rating
2. Model Size Reduction (Stage 5, Experiment S4):
   - Pre-computed model keeping only the top-`l` most similar items per item.
3. Neighbourhood Selection & Weighted-Sum Prediction:
   - Selects top-`k` items rated by target user `u` with positive similarity `s_{i,j} > 0`.
   - Predicts `sum(s_{i,j} * r_{u,j}) / sum(s_{i,j})`.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import numpy as np


ItemSimilarityKind = Literal["adjusted_cosine", "cosine", "pearson"]
AdjustedCosineNormKind = Literal["full", "corated"]


class ItemBasedCollaborativeFilteringEngine:
    """
    Tunable Item-Based Neighbourhood Collaborative Filtering Recommender.

    Default configuration matches Sarwar et al. (2001) / project specification:
    - similarity_kind = 'adjusted_cosine'
    - neighbourhood_size = 30
    - model_size = None (keep all positive similarities)
    """

    def __init__(
        self,
        similarity_kind: ItemSimilarityKind = "adjusted_cosine",
        neighbourhood_size: Optional[int] = 30,
        model_size: Optional[int] = None,
        adjusted_cosine_norm: AdjustedCosineNormKind = "full",
        clip_predictions: bool = True,
    ) -> None:
        if neighbourhood_size is not None and neighbourhood_size <= 0:
            raise ValueError(
                f"neighbourhood_size must be positive or None, got {neighbourhood_size}"
            )
        if model_size is not None and model_size <= 0:
            raise ValueError(
                f"model_size must be positive or None, got {model_size}"
            )
        self.similarity_kind: ItemSimilarityKind = similarity_kind
        self.neighbourhood_size: Optional[int] = neighbourhood_size
        self.model_size: Optional[int] = model_size
        self.adjusted_cosine_norm: AdjustedCosineNormKind = adjusted_cosine_norm
        self.clip_predictions: bool = clip_predictions

        self.rating_matrix_: np.ndarray | None = None
        self.rated_mask_: np.ndarray | None = None
        self.similarity_matrix_: np.ndarray | None = None

    def fit(self, train_rating_matrix: np.ndarray) -> "ItemBasedCollaborativeFilteringEngine":
        """
        Compute the item-item similarity matrix and optionally prune to top-`l` per item.

        Parameters
        ----------
        train_rating_matrix : np.ndarray
            Shape (num_users, num_items) with `np.nan` for unrated entries.

        Returns
        -------
        self : ItemBasedCollaborativeFilteringEngine
        """
        self.rating_matrix_ = train_rating_matrix.astype(np.float64, copy=True)
        self.rated_mask_ = ~np.isnan(self.rating_matrix_)
        if not np.any(self.rated_mask_):
            raise ValueError("Training rating matrix contains no ratings.")
        num_users, num_items = self.rating_matrix_.shape
        mask_float = self.rated_mask_.astype(np.float64)

        if self.similarity_kind == "adjusted_cosine":
            user_counts = self.rated_mask_.sum(axis=1)
            user_sums = np.nansum(self.rating_matrix_, axis=1)
            global_mean = float(np.nanmean(self.rating_matrix_))
            user_means = np.where(
                user_counts > 0,
                user_sums / np.maximum(user_counts, 1),
                global_mean,
            )
            user_centered = np.where(
                self.rated_mask_,
                self.rating_matrix_ - user_means[:, np.newaxis],
                0.0,
            )
            numerator = user_centered.T @ user_centered

            if self.adjusted_cosine_norm == "full":
                item_norms = np.linalg.norm(user_centered, axis=0)
                denom = np.outer(item_norms, item_norms)
                S = np.divide(
                    numerator,
                    denom,
                    out=np.zeros((num_items, num_items), dtype=np.float64),
                    where=denom > 1e-12,
                )
            elif self.adjusted_cosine_norm == "corated":
                sum_sq_left = (user_centered.T ** 2) @ mask_float
                denom = np.sqrt(sum_sq_left * sum_sq_left.T)
                corated = mask_float.T @ mask_float
                valid = (denom > 1e-12) & (corated >= 2)
                S = np.divide(
                    numerator,
                    denom,
                    out=np.zeros((num_items, num_items), dtype=np.float64),
                    where=valid,
                )
            else:
                raise ValueError(
                    f"Unknown adjusted_cosine_norm: {self.adjusted_cosine_norm}"
                )

        elif self.similarity_kind == "cosine":
            filled = np.where(self.rated_mask_, self.rating_matrix_, 0.0)
            item_norms = np.linalg.norm(filled, axis=0)
            denom = np.outer(item_norms, item_norms)
            S = np.divide(
                filled.T @ filled,
                denom,
                out=np.zeros((num_items, num_items), dtype=np.float64),
                where=denom > 1e-12,
            )

        elif self.similarity_kind == "pearson":
            item_counts = self.rated_mask_.sum(axis=0)
            item_sums = np.nansum(self.rating_matrix_, axis=0)
            global_mean = float(np.nanmean(self.rating_matrix_))
            item_means = np.where(
                item_counts > 0,
                item_sums / np.maximum(item_counts, 1),
                global_mean,
            )
            item_centered = np.where(
                self.rated_mask_,
                self.rating_matrix_ - item_means[np.newaxis, :],
                0.0,
            )
            numerator = item_centered.T @ item_centered
            sum_sq_left = (item_centered.T ** 2) @ mask_float
            denom = np.sqrt(sum_sq_left * sum_sq_left.T)
            corated = mask_float.T @ mask_float
            valid = (denom > 1e-12) & (corated >= 2)
            S = np.divide(
                numerator,
                denom,
                out=np.zeros((num_items, num_items), dtype=np.float64),
                where=valid,
            )
        else:
            raise ValueError(f"Unknown similarity_kind: {self.similarity_kind}")

        np.fill_diagonal(S, 0.0)
        S = np.clip(S, -1.0, 1.0)

        # Keep only positive similarities for weighted-sum prediction
        S = np.where(S > 0.0, S, 0.0)

        # Stage 5 (Reduce): if model_size `l` is specified, retain only top-l per item
        if self.model_size is not None and self.model_size < num_items:
            pruned = np.zeros_like(S)
            l_val = self.model_size
            for i in range(num_items):
                row = S[i]
                pos_idx = np.flatnonzero(row > 0.0)
                if len(pos_idx) <= l_val:
                    pruned[i, pos_idx] = row[pos_idx]
                else:
                    # Note: np.argpartition breaks exact similarity ties by index order.
                    top_local = np.argpartition(row[pos_idx], -l_val)[-l_val:]
                    chosen = pos_idx[top_local]
                    pruned[i, chosen] = row[chosen]
            S = pruned

        self.similarity_matrix_ = S
        return self

    def predict_batch(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Predict ratings for a batch of 0-based (user_index, item_index) pairs.

        Returns `np.nan` when the user has rated no positively-similar items in the
        model for the target item (counts against coverage).
        """
        if (
            self.similarity_matrix_ is None
            or self.rated_mask_ is None
            or self.rating_matrix_ is None
        ):
            raise RuntimeError("Engine must be fitted before calling predict_batch.")

        num_queries = len(user_indices)
        predictions = np.full(num_queries, np.nan, dtype=np.float64)

        # Group queries by user_index so we slice each user's rated items once.
        unique_users, inverse_idx = np.unique(user_indices, return_inverse=True)

        for user_pos, user_idx in enumerate(unique_users):
            rated_items = np.flatnonzero(self.rated_mask_[user_idx])
            if len(rated_items) == 0:
                continue

            user_ratings = self.rating_matrix_[user_idx, rated_items]  # shape (R,)
            query_positions = np.flatnonzero(inverse_idx == user_pos)
            q_items = item_indices[query_positions]

            # Similarities between queried items and user's rated items: shape (Q, R)
            sim_submatrix = self.similarity_matrix_[q_items][:, rated_items]
            valid = sim_submatrix > 1e-12
            k_val = self.neighbourhood_size

            if k_val is not None and len(rated_items) > k_val:
                scores = np.where(valid, sim_submatrix, -1.0)
                # Note: np.argpartition breaks exact similarity ties by index order.
                top_idx = np.argpartition(scores, -k_val, axis=1)[:, -k_val:]
                sel_sims = np.take_along_axis(sim_submatrix, top_idx, axis=1)
                sel_valid = np.take_along_axis(valid, top_idx, axis=1)
                sel_sims = np.where(sel_valid, sel_sims, 0.0)
                sel_ratings = user_ratings[top_idx]
                num = np.sum(sel_sims * sel_ratings, axis=1)
                den = np.sum(sel_sims, axis=1)
            else:
                sel_sims = np.where(valid, sim_submatrix, 0.0)
                num = sel_sims @ user_ratings
                den = np.sum(sel_sims, axis=1)

            has_nbr = den > 1e-12
            preds = np.divide(
                num,
                den,
                out=np.full(len(query_positions), np.nan, dtype=np.float64),
                where=has_nbr,
            )
            if self.clip_predictions:
                preds = np.where(has_nbr, np.clip(preds, 1.0, 5.0), np.nan)
            predictions[query_positions] = preds

        return predictions

    def recommend_top_n_for_user(
        self,
        user_index: int,
        top_n: int = 10,
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N item recommendations (0-based item_index, predicted_rating)
        for a single user across all items not yet rated in the training set.
        """
        if self.rated_mask_ is None:
            raise RuntimeError("Engine must be fitted before generating recommendations.")
        unrated_items = np.flatnonzero(~self.rated_mask_[user_index])
        if len(unrated_items) == 0:
            return []
        user_arr = np.full(len(unrated_items), user_index, dtype=np.int32)
        preds = self.predict_batch(user_arr, unrated_items)
        valid_mask = ~np.isnan(preds)
        valid_items = unrated_items[valid_mask]
        valid_preds = preds[valid_mask]
        order = np.argsort(-valid_preds, kind="mergesort")[:top_n]
        return [(int(valid_items[idx]), float(valid_preds[idx])) for idx in order]
