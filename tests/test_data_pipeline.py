"""Unit tests for Stage 1-3 data pipeline (`src/data_pipeline.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_pipeline import (
    build_id_mappings,
    build_zero_indexed_rating_matrix,
    clean_and_audit_ratings_dataframe,
    compute_dataset_summary_statistics,
    create_random_train_test_split,
)


def test_clean_and_audit_removes_nans_duplicates_and_out_of_range() -> None:
    raw_df = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, np.nan],
            "item_id": [10, 10, 11, 10, 12, 10, 10],
            "rating": [2.0, 5.0, 0.0, 6.0, 4.0, 3.0, 4.0],
            "timestamp": [100, 200, 300, 400, 500, 600, 700],
        }
    )

    cleaned, dup_count, oor_count = clean_and_audit_ratings_dataframe(raw_df)

    # (1, 10) duplicated -> keep timestamp=200 (rating=5.0)
    # (1, 11) rating=0.0 -> out of range
    # (2, 10) rating=6.0 -> out of range
    # (nan, 10) -> dropped before duplicate/range checks
    assert dup_count == 1
    assert oor_count == 2
    assert len(cleaned) == 3
    assert cleaned["user_id"].dtype == np.int32
    assert cleaned["item_id"].dtype == np.int32
    assert cleaned["rating"].dtype == np.float64

    kept_1_10 = cleaned[(cleaned["user_id"] == 1) & (cleaned["item_id"] == 10)]["rating"].iloc[0]
    assert kept_1_10 == pytest.approx(5.0)


def test_compute_dataset_summary_statistics() -> None:
    df = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 3],
            "item_id": [10, 20, 10, 30],
            "rating": [5.0, 3.0, 4.0, 2.0],
            "timestamp": [1, 2, 3, 4],
        }
    )

    stats = compute_dataset_summary_statistics(df, duplicate_count=1, out_of_range_count=2)

    assert stats.num_users == 3
    assert stats.num_items == 3
    assert stats.num_ratings == 4
    # 9 cells, 4 rated -> 5/9 unrated = 55.555...%
    assert stats.matrix_sparsity_percent == pytest.approx(100.0 * 5.0 / 9.0)
    assert stats.global_mean_rating == pytest.approx(3.5)
    assert stats.min_ratings_per_user == 1
    assert stats.median_ratings_per_user == pytest.approx(1.0)
    assert stats.max_ratings_per_user == 2
    assert stats.min_ratings_per_item == 1
    assert stats.max_ratings_per_item == 2
    assert stats.rating_value_counts == {2: 1, 3: 1, 4: 1, 5: 1}
    assert stats.duplicate_rows_found == 1
    assert stats.out_of_range_rows_found == 2


def test_create_random_train_test_split_reproducibility_and_disjointness(
    sample_ratings_df: pd.DataFrame,
) -> None:
    train_a, test_a = create_random_train_test_split(sample_ratings_df, training_fraction=0.8, random_seed=1)
    train_b, test_b = create_random_train_test_split(sample_ratings_df, training_fraction=0.8, random_seed=1)
    train_c, _ = create_random_train_test_split(sample_ratings_df, training_fraction=0.8, random_seed=2)

    assert len(train_a) + len(test_a) == len(sample_ratings_df)
    assert len(train_a) == int(round(0.8 * len(sample_ratings_df)))
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    assert not train_a.equals(train_c)

    train_pairs = set(zip(train_a["user_id"], train_a["item_id"]))
    test_pairs = set(zip(test_a["user_id"], test_a["item_id"]))
    assert train_pairs.isdisjoint(test_pairs)


@pytest.mark.parametrize("bad_frac", [0.0, 1.0, -0.2, 1.5])
def test_create_random_train_test_split_rejects_invalid_fraction(
    sample_ratings_df: pd.DataFrame, bad_frac: float
) -> None:
    with pytest.raises(ValueError, match="training_fraction"):
        create_random_train_test_split(sample_ratings_df, training_fraction=bad_frac, random_seed=1)


def test_build_id_mappings_and_zero_indexed_matrix_keeps_unrated_as_nan() -> None:
    df = pd.DataFrame(
        {
            "user_id": [100, 250],
            "item_id": [500, 900],
            "rating": [4.0, 2.0],
        }
    )

    u_map, i_map = build_id_mappings(df)
    assert u_map == {100: 0, 250: 1}
    assert i_map == {500: 0, 900: 1}

    mat = build_zero_indexed_rating_matrix(
        df,
        num_users=2,
        num_items=2,
        user_id_to_idx=u_map,
        item_id_to_idx=i_map,
    )
    assert mat.shape == (2, 2)
    assert mat[0, 0] == pytest.approx(4.0)
    assert mat[1, 1] == pytest.approx(2.0)
    assert np.isnan(mat[0, 1])
    assert np.isnan(mat[1, 0])
