"""Shared pytest configuration and synthetic fixtures for the CF project."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"

for path_str in (str(ROOT_DIR), str(SRC_DIR)):
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


@pytest.fixture
def sample_rating_matrix() -> np.ndarray:
    """
    A small 4-user x 5-item rating matrix with `np.nan` for unrated cells.

    User 0: [5, 3, nan, 1, nan]
    User 1: [4, nan, 2, 1, 5]
    User 2: [1, 2, nan, 5, 4]
    User 3: [nan, 3, 4, nan, 2]
    """
    return np.array(
        [
            [5.0, 3.0, np.nan, 1.0, np.nan],
            [4.0, np.nan, 2.0, 1.0, 5.0],
            [1.0, 2.0, np.nan, 5.0, 4.0],
            [np.nan, 3.0, 4.0, np.nan, 2.0],
        ],
        dtype=np.float64,
    )


@pytest.fixture
def sample_ratings_df() -> pd.DataFrame:
    """Small clean ratings DataFrame with non-contiguous IDs for split/eval tests."""
    rows = []
    rng = np.random.default_rng(42)
    user_ids = [10, 20, 30, 40, 50, 60]
    item_ids = [101, 102, 103, 104, 105, 106, 107, 108]
    ts = 1000
    for u in user_ids:
        for i in item_ids:
            if rng.random() < 0.75:
                rows.append(
                    {
                        "user_id": u,
                        "item_id": i,
                        "rating": float(rng.integers(1, 6)),
                        "timestamp": ts,
                    }
                )
                ts += 1
    return pd.DataFrame(rows)
