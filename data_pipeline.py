"""
Stage 1-3: Data Acquisition, Understanding, Cleaning, and Train/Test Splitting.

This module handles downloading the MovieLens-100K dataset from GroupLens,
loading rating and movie metadata tables, auditing data quality (duplicates,
out-of-range ratings, missing values), computing descriptive statistics, and
creating leak-free random train/test splits.
"""

from __future__ import annotations

import os
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


MOVIELENS_100K_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


@dataclass
class DatasetSummaryStatistics:
    """Container for descriptive statistics of the cleaned MovieLens-100K dataset."""

    num_users: int
    num_items: int
    num_ratings: int
    matrix_sparsity_percent: float
    global_mean_rating: float
    global_std_rating: float
    min_ratings_per_user: int
    median_ratings_per_user: float
    max_ratings_per_user: int
    min_ratings_per_item: int
    median_ratings_per_item: float
    max_ratings_per_item: int
    rating_value_counts: Dict[int, int]
    duplicate_rows_found: int
    out_of_range_rows_found: int


def download_and_extract_movielens_100k(
    target_directory: str | Path = "data",
    dataset_url: str = MOVIELENS_100K_URL,
) -> Path:
    """
    Download and extract the MovieLens-100K dataset if not already present.

    Parameters
    ----------
    target_directory : str or Path
        Directory where `ml-100k.zip` and the extracted `ml-100k/` folder will live.
    dataset_url : str
        Official GroupLens download URL for MovieLens-100K.

    Returns
    -------
    Path
        Path to the extracted `ml-100k` directory containing `u.data` and `u.item`.
    """
    target_path = Path(target_directory)
    target_path.mkdir(parents=True, exist_ok=True)
    extracted_dir = target_path / "ml-100k"
    ratings_file = extracted_dir / "u.data"

    if ratings_file.exists():
        return extracted_dir

    zip_path = target_path / "ml-100k.zip"
    if not zip_path.exists():
        print(f"Downloading MovieLens-100K from {dataset_url} ...")
        try:
            import certifi

            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ssl_ctx = ssl.create_default_context()
        with urllib.request.urlopen(dataset_url, context=ssl_ctx) as resp, open(
            zip_path, "wb"
        ) as out_f:
            out_f.write(resp.read())

    print(f"Extracting {zip_path} to {target_path} ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_path)

    if not ratings_file.exists():
        raise FileNotFoundError(
            f"Expected ratings file not found after extraction: {ratings_file}"
        )
    return extracted_dir


def load_movielens_ratings_and_movies(
    dataset_directory: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load `u.data` (ratings) and `u.item` (movie titles/metadata) from MovieLens-100K.

    Parameters
    ----------
    dataset_directory : str or Path
        Path to the extracted `ml-100k` directory.

    Returns
    -------
    ratings_df : pd.DataFrame
        Columns: ['user_id', 'item_id', 'rating', 'timestamp'].
    movies_df : pd.DataFrame
        Columns: ['item_id', 'title', 'release_date'].
    """
    base_dir = Path(dataset_directory)
    ratings_path = base_dir / "u.data"
    movies_path = base_dir / "u.item"

    ratings_df = pd.read_csv(
        ratings_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
    )

    # `u.item` is pipe-delimited and Latin-1 encoded; first 3 fields are id, title, date.
    movies_df = pd.read_csv(
        movies_path,
        sep="|",
        encoding="latin-1",
        usecols=[0, 1, 2],
        names=["item_id", "title", "release_date"],
        engine="python",
    )

    return ratings_df, movies_df


def clean_and_audit_ratings_dataframe(
    raw_ratings_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Perform Stage 3 data cleaning checks without filling missing matrix entries with zero.

    Checks performed:
    1. Drop any rows with NaN in user_id, item_id, or rating.
    2. Identify and remove exact (user_id, item_id) duplicates, keeping the latest timestamp.
    3. Identify and remove impossible ratings outside the valid discrete scale [1, 5].

    Parameters
    ----------
    raw_ratings_df : pd.DataFrame
        Raw ratings table loaded from `u.data`.

    Returns
    -------
    cleaned_df : pd.DataFrame
        Cleaned ratings DataFrame with contiguous integer types.
    duplicate_count : int
        Number of duplicate (user_id, item_id) pairs removed.
    out_of_range_count : int
        Number of rows with ratings outside [1, 5] removed.
    """
    df = raw_ratings_df.dropna(subset=["user_id", "item_id", "rating"]).copy()

    # Sort by timestamp so that if duplicates exist, we retain the most recent rating.
    df = df.sort_values("timestamp", na_position="first")
    duplicate_mask = df.duplicated(subset=["user_id", "item_id"], keep="last")
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count > 0:
        df = df.loc[~duplicate_mask].copy()

    valid_rating_mask = df["rating"].between(1, 5)
    out_of_range_count = int((~valid_rating_mask).sum())
    if out_of_range_count > 0:
        df = df.loc[valid_rating_mask].copy()

    df["user_id"] = df["user_id"].astype(np.int32)
    df["item_id"] = df["item_id"].astype(np.int32)
    df["rating"] = df["rating"].astype(np.float64)
    df = df.reset_index(drop=True)

    return df, duplicate_count, out_of_range_count


def compute_dataset_summary_statistics(
    cleaned_ratings_df: pd.DataFrame,
    duplicate_count: int = 0,
    out_of_range_count: int = 0,
) -> DatasetSummaryStatistics:
    """
    Compute Stage 2 descriptive statistics for MovieLens-100K.

    Parameters
    ----------
    cleaned_ratings_df : pd.DataFrame
        Cleaned ratings DataFrame.
    duplicate_count : int
        Count of duplicates observed during cleaning.
    out_of_range_count : int
        Count of out-of-range ratings observed during cleaning.

    Returns
    -------
    DatasetSummaryStatistics
        Structured summary object with counts, sparsity, and per-user/item distributions.
    """
    num_users = int(cleaned_ratings_df["user_id"].nunique())
    num_items = int(cleaned_ratings_df["item_id"].nunique())
    num_ratings = int(len(cleaned_ratings_df))

    total_cells = num_users * num_items
    sparsity_pct = 100.0 * (1.0 - num_ratings / total_cells)

    user_counts = cleaned_ratings_df.groupby("user_id")["rating"].count()
    item_counts = cleaned_ratings_df.groupby("item_id")["rating"].count()
    value_counts = (
        cleaned_ratings_df["rating"]
        .astype(int)
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return DatasetSummaryStatistics(
        num_users=num_users,
        num_items=num_items,
        num_ratings=num_ratings,
        matrix_sparsity_percent=float(sparsity_pct),
        global_mean_rating=float(cleaned_ratings_df["rating"].mean()),
        global_std_rating=float(cleaned_ratings_df["rating"].std(ddof=1)),
        min_ratings_per_user=int(user_counts.min()),
        median_ratings_per_user=float(user_counts.median()),
        max_ratings_per_user=int(user_counts.max()),
        min_ratings_per_item=int(item_counts.min()),
        median_ratings_per_item=float(item_counts.median()),
        max_ratings_per_item=int(item_counts.max()),
        rating_value_counts={int(k): int(v) for k, v in value_counts.items()},
        duplicate_rows_found=duplicate_count,
        out_of_range_rows_found=out_of_range_count,
    )


def create_random_train_test_split(
    ratings_df: pd.DataFrame,
    training_fraction: float = 0.8,
    random_seed: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split ratings randomly into training and test sets following Sarwar et al. (2001).

    Parameters
    ----------
    ratings_df : pd.DataFrame
        Cleaned ratings DataFrame.
    training_fraction : float
        Proportion `x` of ratings assigned to the training set (default 0.8).
    random_seed : int
        NumPy random seed for reproducible shuffling (project uses seeds 1, 2, 3).

    Returns
    -------
    train_df : pd.DataFrame
        Training ratings subset.
    test_df : pd.DataFrame
        Held-out test ratings subset.
    """
    if not 0.0 < training_fraction < 1.0:
        raise ValueError(f"training_fraction must be in (0, 1), got {training_fraction}")

    rng = np.random.default_rng(random_seed)
    shuffled_indices = rng.permutation(len(ratings_df))
    split_point = int(round(training_fraction * len(ratings_df)))

    train_indices = shuffled_indices[:split_point]
    test_indices = shuffled_indices[split_point:]

    train_df = ratings_df.iloc[train_indices].reset_index(drop=True)
    test_df = ratings_df.iloc[test_indices].reset_index(drop=True)
    return train_df, test_df


def build_id_mappings(
    ratings_df: pd.DataFrame,
) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Build deterministic 0-based index mappings for user_id and item_id.

    Avoids assuming contiguous 1..N IDs in downstream matrix indexing.
    """
    unique_users = sorted(int(u) for u in ratings_df["user_id"].unique())
    unique_items = sorted(int(i) for i in ratings_df["item_id"].unique())
    user_id_to_idx = {uid: idx for idx, uid in enumerate(unique_users)}
    item_id_to_idx = {iid: idx for idx, iid in enumerate(unique_items)}
    return user_id_to_idx, item_id_to_idx


def build_zero_indexed_rating_matrix(
    train_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    user_id_to_idx: Dict[int, int] | None = None,
    item_id_to_idx: Dict[int, int] | None = None,
) -> np.ndarray:
    """
    Build a dense (num_users x num_items) rating matrix using NaN for unrated entries.

    Important: Unrated entries are strictly kept as `np.nan` (never filled with 0),
    in accordance with Stage 3 cleaning rules. When explicit ID dictionaries are
    provided, IDs are mapped via `user_id_to_idx` and `item_id_to_idx` instead of
    assuming contiguous 1..N IDs.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training ratings DataFrame.
    num_users : int
        Total number of users (943 for ML-100K).
    num_items : int
        Total number of items (1682 for ML-100K).
    user_id_to_idx : dict, optional
        Mapping from raw `user_id` to 0-based row index.
    item_id_to_idx : dict, optional
        Mapping from raw `item_id` to 0-based column index.

    Returns
    -------
    np.ndarray
        Float64 matrix of shape (num_users, num_items) with `np.nan` for missing entries.
    """
    rating_matrix = np.full((num_users, num_items), np.nan, dtype=np.float64)
    if user_id_to_idx is not None:
        user_indices = train_df["user_id"].map(user_id_to_idx).to_numpy(dtype=np.int32)
    else:
        user_indices = train_df["user_id"].to_numpy(dtype=np.int32) - 1

    if item_id_to_idx is not None:
        item_indices = train_df["item_id"].map(item_id_to_idx).to_numpy(dtype=np.int32)
    else:
        item_indices = train_df["item_id"].to_numpy(dtype=np.int32) - 1

    ratings = train_df["rating"].to_numpy(dtype=np.float64)
    rating_matrix[user_indices, item_indices] = ratings
    return rating_matrix
