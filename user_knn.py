"""
User-Based kNN Collaborative Filtering Engine (Herlocker et al., SIGIR 1999).

Implements the three-stage algorithmic framework of Herlocker et al. (1999)
using pure NumPy vectorization:
1. Similarity Weighting:
   - Pearson correlation (co-rated items)
   - Spearman rank correlation (co-rated items, average tie-breaking)
   - Raw vector cosine similarity
   With optional significance weighting: `none` or `n/50` (`min(n, 50) / 50`).
2. Neighbourhood Selection (among users who rated the target item):
   - `best_n`: top-k neighbours ranked by |w_{a,u}| (or all if k is None)
   - `threshold`: all neighbours with |w_{a,u}| > tau
3. Rating Normalization & Prediction:
   - `none`: weighted average of raw neighbour ratings
   - `deviation_from_mean`: r_bar_a + sum(w * (r_{u,i} - r_bar_u)) / sum(|w|)
   - `z_score`: r_bar_a + sigma_a * sum(w * z_{u,i}) / sum(|w|)
"""

from __future__ import annotations

from typing import List, Literal, Optional, Tuple

import numpy as np


UserSimilarityKind = Literal["pearson", "spearman", "cosine"]
SignificanceWeightingKind = Literal["none", "n_over_50"]
NeighbourSelectionKind = Literal["best_n", "threshold"]
NormalizationKind = Literal["none", "deviation_from_mean", "z_score"]


def _compute_average_ranks_1d(values: np.ndarray) -> np.ndarray:
    """
    Compute average ranks (1-based) for a 1D array of ratings, handling ties properly.

    Implemented in pure NumPy to avoid external dependencies in the core kNN engine.
    """
    n = len(values)
    if n == 0:
        return values.copy()
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        # Average 1-based rank for tied slice [i, j)
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


class UserBasedCollaborativeFilteringEngine:
    """
    Tunable User-Based Neighbourhood Collaborative Filtering Recommender.

    Default configuration matches Herlocker et al. (1999) recommendations:
    - similarity_kind = 'pearson'
    - significance_weighting = 'n_over_50'
    - neighbour_selection = 'best_n'
    - neighbourhood_size = 30
    - normalization = 'deviation_from_mean'
    """

    def __init__(
        self,
        similarity_kind: UserSimilarityKind = "pearson",
        significance_weighting: SignificanceWeightingKind = "n_over_50",
        neighbour_selection: NeighbourSelectionKind = "best_n",
        neighbourhood_size: Optional[int] = 30,
        similarity_threshold: float = 0.0,
        normalization: NormalizationKind = "deviation_from_mean",
        clip_predictions: bool = True,
    ) -> None:
        if neighbourhood_size is not None and neighbourhood_size <= 0:
            raise ValueError(
                f"neighbourhood_size must be positive or None, got {neighbourhood_size}"
            )
        self.similarity_kind: UserSimilarityKind = similarity_kind
        self.significance_weighting: SignificanceWeightingKind = significance_weighting
        self.neighbour_selection: NeighbourSelectionKind = neighbour_selection
        self.neighbourhood_size: Optional[int] = neighbourhood_size
        self.similarity_threshold: float = similarity_threshold
        self.normalization: NormalizationKind = normalization
        self.clip_predictions: bool = clip_predictions

        # Learned training state (strictly from training matrix)
        self.rating_matrix_: np.ndarray | None = None
        self.rated_mask_: np.ndarray | None = None
        self.user_means_: np.ndarray | None = None
        self.user_stds_: np.ndarray | None = None
        self.normalized_matrix_: np.ndarray | None = None
        self.similarity_matrix_: np.ndarray | None = None
        self.corated_counts_: np.ndarray | None = None

    def fit(self, train_rating_matrix: np.ndarray) -> "UserBasedCollaborativeFilteringEngine":
        """
        Compute user statistics, normalized rating matrix, and user-user similarities.

        Parameters
        ----------
        train_rating_matrix : np.ndarray
            Shape (num_users, num_items) with `np.nan` for unrated entries.

        Returns
        -------
        self : UserBasedCollaborativeFilteringEngine
        """
        self.rating_matrix_ = train_rating_matrix.astype(np.float64, copy=True)
        self.rated_mask_ = ~np.isnan(self.rating_matrix_)
        if not np.any(self.rated_mask_):
            raise ValueError("Training rating matrix contains no ratings.")
        num_users, num_items = self.rating_matrix_.shape

        global_mean = float(np.nanmean(self.rating_matrix_))
        user_counts = self.rated_mask_.sum(axis=1)
        user_sums = np.nansum(self.rating_matrix_, axis=1)
        self.user_means_ = np.where(
            user_counts > 0,
            user_sums / np.maximum(user_counts, 1),
            global_mean,
        )

        # Sample std (ddof=1) per user; guard against 0 std (constant raters).
        centered = np.where(
            self.rated_mask_,
            self.rating_matrix_ - self.user_means_[:, np.newaxis],
            0.0,
        )
        sq_sums = np.sum(centered ** 2, axis=1)
        self.user_stds_ = np.where(
            user_counts > 1,
            np.sqrt(sq_sums / np.maximum(user_counts - 1, 1)),
            0.0,
        )

        # Precompute the rating representation used during prediction aggregation
        if self.normalization == "none":
            self.normalized_matrix_ = np.where(self.rated_mask_, self.rating_matrix_, 0.0)
        elif self.normalization == "deviation_from_mean":
            self.normalized_matrix_ = centered
        elif self.normalization == "z_score":
            safe_stds = np.where(self.user_stds_ > 1e-12, self.user_stds_, 1.0)
            z_mat = centered / safe_stds[:, np.newaxis]
            # Users with zero variance contribute 0 standardized deviation
            z_mat[self.user_stds_ <= 1e-12, :] = 0.0
            self.normalized_matrix_ = z_mat
        else:
            raise ValueError(f"Unknown normalization kind: {self.normalization}")

        # Co-rated item count matrix N_co[a, u] = |I_a ∩ I_u|
        mask_float = self.rated_mask_.astype(np.float64)
        self.corated_counts_ = mask_float @ mask_float.T

        # Compute raw user-user similarity matrix W
        if self.similarity_kind == "pearson":
            W = self._compute_corated_pearson_matrix(centered, mask_float)
        elif self.similarity_kind == "spearman":
            W = self._compute_corated_spearman_matrix()
        elif self.similarity_kind == "cosine":
            # Raw cosine uses full-vector L2 norms over all rated items per user
            # (unlike co-rated Pearson/Spearman, which require corated_counts >= 2).
            filled = np.where(self.rated_mask_, self.rating_matrix_, 0.0)
            norms = np.linalg.norm(filled, axis=1)
            denom = np.outer(norms, norms)
            W = np.divide(
                filled @ filled.T,
                denom,
                out=np.zeros((num_users, num_users), dtype=np.float64),
                where=denom > 1e-12,
            )
        else:
            raise ValueError(f"Unknown similarity_kind: {self.similarity_kind}")

        # Apply significance weighting (Herlocker et al. 1999, Section 5.2)
        if self.significance_weighting == "n_over_50":
            sig_factor = np.minimum(self.corated_counts_, 50.0) / 50.0
            W = W * sig_factor
        elif self.significance_weighting != "none":
            raise ValueError(
                f"Unknown significance_weighting: {self.significance_weighting}"
            )

        np.fill_diagonal(W, 0.0)
        self.similarity_matrix_ = W
        return self

    def _compute_corated_pearson_matrix(
        self,
        centered_matrix: np.ndarray,
        mask_float: np.ndarray,
    ) -> np.ndarray:
        """
        Compute co-rated Pearson correlation across all user pairs in vectorized form.

        For each pair (a, u), the denominator sums squared deviations around each user's
        mean strictly over items co-rated by both `a` and `u` (a co-rated variant of
        Herlocker et al. 1999, Eq. 2, ensuring correlations remain in [-1, 1]).
        """
        numerator = centered_matrix @ centered_matrix.T
        sum_sq_left = (centered_matrix ** 2) @ mask_float.T
        sum_sq_right = sum_sq_left.T
        denom = np.sqrt(sum_sq_left * sum_sq_right)

        # Require at least 2 co-rated items and positive denominator
        valid = (denom > 1e-12) & (self.corated_counts_ >= 2)
        W = np.divide(
            numerator,
            denom,
            out=np.zeros_like(numerator, dtype=np.float64),
            where=valid,
        )
        return np.clip(W, -1.0, 1.0)

    def _compute_corated_spearman_matrix(self) -> np.ndarray:
        """
        Compute exact co-rated Spearman rank correlation across all user pairs
        (Herlocker et al. 1999, Eq. 3), ranking and centering strictly over the
        co-rated items `I_{a,u}` for each pair `(a, u)` with `|I_{a,u}| >= 2`.
        """
        assert self.rating_matrix_ is not None
        assert self.rated_mask_ is not None
        assert self.corated_counts_ is not None

        num_users = self.rating_matrix_.shape[0]
        W = np.zeros((num_users, num_users), dtype=np.float64)
        unique_vals = np.unique(self.rating_matrix_[self.rated_mask_])

        if len(unique_vals) <= 32:
            for a in range(num_users):
                a_items = np.flatnonzero(self.rated_mask_[a])
                if len(a_items) < 2:
                    continue
                u_cand = np.flatnonzero(self.corated_counts_[a, a + 1 :] >= 2) + (a + 1)
                if len(u_cand) == 0:
                    continue

                a_vals = self.rating_matrix_[a, a_items]
                um = self.rated_mask_[u_cand][:, a_items]
                uv = np.where(um, self.rating_matrix_[u_cand][:, a_items], 0.0)
                n_co = um.sum(axis=1, keepdims=True)
                mean_r = 0.5 * (n_co + 1.0)

                ra = np.zeros_like(uv)
                ru = np.zeros_like(uv)
                lt_a = np.zeros(len(u_cand), dtype=np.float64)
                lt_u = np.zeros(len(u_cand), dtype=np.float64)

                for v in unique_vals:
                    a_is_v = (a_vals == v)[None, :] & um
                    cnt_a = a_is_v.sum(axis=1)
                    rank_a = lt_a + 0.5 * (cnt_a + 1.0)
                    ra = np.where(a_is_v, rank_a[:, None], ra)
                    lt_a += cnt_a

                    u_is_v = (uv == v) & um
                    cnt_u = u_is_v.sum(axis=1)
                    rank_u = lt_u + 0.5 * (cnt_u + 1.0)
                    ru = np.where(u_is_v, rank_u[:, None], ru)
                    lt_u += cnt_u

                ra = np.where(um, ra - mean_r, 0.0)
                ru = np.where(um, ru - mean_r, 0.0)
                num = np.sum(ra * ru, axis=1)
                den = np.sqrt(np.sum(ra ** 2, axis=1) * np.sum(ru ** 2, axis=1))
                w = np.divide(num, den, out=np.zeros(len(u_cand)), where=den > 1e-12)
                w = np.clip(w, -1.0, 1.0)
                W[a, u_cand] = w
                W[u_cand, a] = w
        else:
            for a in range(num_users):
                u_cand = np.flatnonzero(self.corated_counts_[a, a + 1 :] >= 2) + (a + 1)
                for u in u_cand:
                    co_mask = self.rated_mask_[a] & self.rated_mask_[u]
                    ra = _compute_average_ranks_1d(self.rating_matrix_[a, co_mask])
                    ru = _compute_average_ranks_1d(self.rating_matrix_[u, co_mask])
                    ra_c = ra - ra.mean()
                    ru_c = ru - ru.mean()
                    den = float(np.sqrt(np.sum(ra_c ** 2) * np.sum(ru_c ** 2)))
                    if den > 1e-12:
                        w = float(np.clip(np.sum(ra_c * ru_c) / den, -1.0, 1.0))
                        W[a, u] = w
                        W[u, a] = w

        return W

    def predict_batch(
        self,
        user_indices: np.ndarray,
        item_indices: np.ndarray,
    ) -> np.ndarray:
        """
        Predict ratings for a batch of 0-based (user_index, item_index) pairs.

        Returns `np.nan` whenever no valid neighbour can be found (which reduces coverage).
        """
        if (
            self.similarity_matrix_ is None
            or self.rated_mask_ is None
            or self.normalized_matrix_ is None
            or self.user_means_ is None
            or self.user_stds_ is None
        ):
            raise RuntimeError("Engine must be fitted before calling predict_batch.")

        num_queries = len(user_indices)
        predictions = np.full(num_queries, np.nan, dtype=np.float64)

        # Group queries by item_index so we slice raters of each item only once.
        unique_items, inverse_idx = np.unique(item_indices, return_inverse=True)

        for item_pos, item_idx in enumerate(unique_items):
            raters = np.flatnonzero(self.rated_mask_[:, item_idx])
            if len(raters) == 0:
                continue

            query_positions = np.flatnonzero(inverse_idx == item_pos)
            q_users = user_indices[query_positions]

            # Weights between queried users and raters of `item_idx`: shape (Q, R)
            weights = self.similarity_matrix_[q_users][:, raters]
            rater_vals = self.normalized_matrix_[raters, item_idx]  # shape (R,)
            abs_w = np.abs(weights)

            if self.neighbour_selection == "best_n":
                valid = abs_w > 1e-12
                k_val = self.neighbourhood_size
                if k_val is not None and len(raters) > k_val:
                    scores = np.where(valid, abs_w, -1.0)
                    # Note: np.argpartition breaks exact |w| ties by index order.
                    top_idx = np.argpartition(scores, -k_val, axis=1)[:, -k_val:]
                    sel_w = np.take_along_axis(weights, top_idx, axis=1)
                    sel_valid = np.take_along_axis(valid, top_idx, axis=1)
                    sel_w = np.where(sel_valid, sel_w, 0.0)
                    sel_vals = rater_vals[top_idx]
                    weighted_sum = np.sum(sel_w * sel_vals, axis=1)
                    sel_abs_sum = np.sum(np.abs(sel_w), axis=1)
                else:
                    sel_w = np.where(valid, weights, 0.0)
                    weighted_sum = sel_w @ rater_vals
                    sel_abs_sum = np.sum(np.abs(sel_w), axis=1)
            elif self.neighbour_selection == "threshold":
                eff_threshold = max(float(self.similarity_threshold), 1e-12)
                valid = abs_w > eff_threshold
                sel_w = np.where(valid, weights, 0.0)
                weighted_sum = sel_w @ rater_vals
                sel_abs_sum = np.sum(np.abs(sel_w), axis=1)
            else:
                raise ValueError(
                    f"Unknown neighbour_selection: {self.neighbour_selection}"
                )

            has_nbr = sel_abs_sum > 1e-12
            agg = np.divide(
                weighted_sum,
                sel_abs_sum,
                out=np.full(len(query_positions), np.nan, dtype=np.float64),
                where=has_nbr,
            )

            if self.normalization == "none":
                preds = agg
            elif self.normalization == "deviation_from_mean":
                preds = self.user_means_[q_users] + agg
            elif self.normalization == "z_score":
                preds = self.user_means_[q_users] + self.user_stds_[q_users] * agg
            else:
                raise ValueError(f"Unknown normalization: {self.normalization}")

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
