"""Unit tests for non-personalized baselines (`src/baselines.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from baselines import NonPersonalizedBaselineRecommender


def test_baseline_strategies_exact_values() -> None:
    # User 0: [5, 3] -> mean = 4.0
    # User 1: [1, nan] -> mean = 1.0
    # User 2: [nan, nan] -> cold-start user, falls back to global mean = 3.0
    # Item 0: [5, 1] -> mean = 3.0; deviations: (5-4)=+1, (1-1)=0 -> avg dev = +0.5
    # Item 1: [3, nan] -> mean = 3.0; deviation: (3-4)=-1 -> avg dev = -1.0
    # Item 2: [nan, nan] -> cold-start item
    mat = np.array(
        [
            [5.0, 3.0, np.nan],
            [1.0, np.nan, np.nan],
            [np.nan, np.nan, np.nan],
        ],
        dtype=np.float64,
    )
    users = np.array([0, 1, 2, 0])
    items = np.array([1, 1, 0, 2])

    g_preds = NonPersonalizedBaselineRecommender("global_mean").fit(mat).predict_batch(users, items)
    np.testing.assert_allclose(g_preds, [3.0, 3.0, 3.0, 3.0])

    i_preds = NonPersonalizedBaselineRecommender("item_mean").fit(mat).predict_batch(users, items)
    # Item 1 mean = 3.0, Item 0 mean = 3.0, Item 2 (unseen) -> global mean = 3.0
    np.testing.assert_allclose(i_preds, [3.0, 3.0, 3.0, 3.0])

    b_model = NonPersonalizedBaselineRecommender("bias_from_mean").fit(mat)
    # (0, 1): 4.0 + (-1.0) = 3.0
    # (1, 1): 1.0 + (-1.0) = 0.0 -> clipped to 1.0
    # (2, 0): 3.0 (fallback) + 0.5 = 3.5
    # (0, 2): 4.0 + 0.0 (fallback) = 4.0
    b_clipped = b_model.predict_batch(users, items, clip_to_valid_range=True)
    np.testing.assert_allclose(b_clipped, [3.0, 1.0, 3.5, 4.0])

    b_unclipped = b_model.predict_batch(users, items, clip_to_valid_range=False)
    np.testing.assert_allclose(b_unclipped, [3.0, 0.0, 3.5, 4.0])


def test_baseline_error_handling() -> None:
    with pytest.raises(ValueError, match="Unsupported baseline strategy"):
        NonPersonalizedBaselineRecommender("unknown")  # type: ignore[arg-type]

    unfitted = NonPersonalizedBaselineRecommender("global_mean")
    with pytest.raises(RuntimeError, match="fitted"):
        unfitted.predict_batch(np.array([0]), np.array([0]))

    all_nan = np.full((2, 2), np.nan)
    with pytest.raises(ValueError, match="no ratings"):
        unfitted.fit(all_nan)
