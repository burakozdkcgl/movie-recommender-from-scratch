"""
Experiment Runner (`run_all_experiments.py`) for Reproducing Herlocker et al. (1999)
and Sarwar et al. (2001) on MovieLens-100K.

Executes all 9 controlled experiments (H1-H5, S1-S4) plus:
- S3 control sweep with `significance_weighting="none"`
- Adjusted-cosine norm ablation (`full` vs `corated`)
- Internal validation split hyperparameter check (no test-set tuning)
- S4 coverage-loss diagnostic at `l=25`

Also exports `build_experiment_specs()` and `run_spec_table()` so `build_notebook.py`
can embed the exact same experiment definitions without duplication.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from baselines import NonPersonalizedBaselineRecommender
from data_pipeline import (
    build_id_mappings,
    build_zero_indexed_rating_matrix,
    clean_and_audit_ratings_dataframe,
    compute_dataset_summary_statistics,
    create_random_train_test_split,
    download_and_extract_movielens_100k,
    load_movielens_ratings_and_movies,
)
from evaluation import evaluate_model_across_seeds, evaluate_recommender_predictions
from item_knn import ItemBasedCollaborativeFilteringEngine
from user_knn import UserBasedCollaborativeFilteringEngine


SEEDS: Tuple[int, ...] = (1, 2, 3)


def build_experiment_specs() -> List[
    Tuple[
        str,
        str,
        List[Tuple[Dict[str, object], float, Optional[str], Callable[[], object]]],
    ]
]:
    """
    Return the declarative list of `(exp_id, csv_filename, variants)` specifications.

    Each variant is `(metadata_dict, training_fraction, cache_key, model_factory)`.
    Sharing `cache_key` across identical `(model_config, training_fraction)` runs
    avoids re-fitting and re-evaluating default configurations multiple times.
    """
    user_default_key = "user_default_pearson_n50_best30_dev"
    item_default_key = "item_default_adjcos_k30_all"
    bias_default_key = "baseline_bias_from_mean"

    return [
        (
            "H1",
            "H1_user_similarity.csv",
            [
                (
                    {"similarity": lbl},
                    0.8,
                    user_default_key if sk == "pearson" else f"user_h1_{sk}",
                    lambda s=sk: UserBasedCollaborativeFilteringEngine(similarity_kind=s),
                )
                for sk, lbl in [
                    ("pearson", "Pearson"),
                    ("spearman", "Spearman"),
                    ("cosine", "Raw Cosine"),
                ]
            ],
        ),
        (
            "H2",
            "H2_significance_weighting.csv",
            [
                (
                    {"similarity": s_lbl, "significance_weighting": w_lbl},
                    0.8,
                    user_default_key
                    if (sk == "pearson" and wk == "n_over_50")
                    else (f"user_h1_{sk}" if wk == "n_over_50" else f"user_h2_{sk}_{wk}"),
                    lambda s=sk, w=wk: UserBasedCollaborativeFilteringEngine(
                        similarity_kind=s, significance_weighting=w
                    ),
                )
                for sk, s_lbl in [
                    ("pearson", "Pearson"),
                    ("spearman", "Spearman"),
                    ("cosine", "Raw Cosine"),
                ]
                for wk, w_lbl in [("none", "None"), ("n_over_50", "n/50")]
            ],
        ),
        (
            "H3_best_n",
            "H3_best_n.csv",
            [
                (
                    {"strategy": "best-n", "parameter": "All" if kv is None else str(kv)},
                    0.8,
                    user_default_key if kv == 30 else f"user_h3_bestn_{kv}",
                    lambda k=kv: UserBasedCollaborativeFilteringEngine(
                        neighbour_selection="best_n", neighbourhood_size=k
                    ),
                )
                for kv in [5, 10, 20, 30, 50, 100, 150, 200, None]
            ],
        ),
        (
            "H3_threshold",
            "H3_threshold.csv",
            [
                (
                    {"strategy": "threshold", "parameter": f"|w| > {t:.1f}"},
                    0.8,
                    "user_h3_bestn_None" if t == 0.0 else f"user_h3_thresh_{t:.1f}",
                    lambda tau=t: UserBasedCollaborativeFilteringEngine(
                        neighbour_selection="threshold", similarity_threshold=tau
                    ),
                )
                for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
            ],
        ),
        (
            "H4",
            "H4_normalization.csv",
            [
                (
                    {"normalization": lbl},
                    0.8,
                    user_default_key if nk == "deviation_from_mean" else f"user_h4_{nk}",
                    lambda n=nk: UserBasedCollaborativeFilteringEngine(normalization=n),
                )
                for nk, lbl in [
                    ("none", "None (Weighted Avg)"),
                    ("deviation_from_mean", "Deviation-from-Mean"),
                    ("z_score", "Z-Score"),
                ]
            ],
        ),
        (
            "H5",
            "H5_baselines.csv",
            [
                (
                    {"baseline": lbl},
                    0.8,
                    bias_default_key if strat == "bias_from_mean" else f"baseline_{strat}",
                    lambda st=strat: NonPersonalizedBaselineRecommender(strategy=st),
                )
                for strat, lbl in [
                    ("global_mean", "Global Mean"),
                    ("item_mean", "Item Mean"),
                    ("bias_from_mean", "Bias-from-Mean"),
                ]
            ],
        ),
        (
            "S1",
            "S1_item_similarity.csv",
            [
                (
                    {"similarity": lbl},
                    0.8,
                    item_default_key if sk == "adjusted_cosine" else f"item_s1_{sk}",
                    lambda s=sk: ItemBasedCollaborativeFilteringEngine(similarity_kind=s),
                )
                for sk, lbl in [
                    ("adjusted_cosine", "Adjusted Cosine"),
                    ("cosine", "Pure Cosine"),
                    ("pearson", "Pearson (Co-rated)"),
                ]
            ],
        ),
        (
            "S1_norm",
            "S1_adjusted_cosine_norm.csv",
            [
                (
                    {"norm_mode": lbl},
                    0.8,
                    item_default_key if nm == "full" else f"item_s1_norm_{nm}",
                    lambda n_mode=nm: ItemBasedCollaborativeFilteringEngine(
                        similarity_kind="adjusted_cosine", adjusted_cosine_norm=n_mode
                    ),
                )
                for nm, lbl in [
                    ("full", "Full-Vector Norm"),
                    ("corated", "Co-rated Norm (min 2)"),
                ]
            ],
        ),
        (
            "S2",
            "S2_item_neighbourhood_size.csv",
            [
                (
                    {"k": kv},
                    0.8,
                    item_default_key if kv == 30 else f"item_s2_k{kv}",
                    lambda k=kv: ItemBasedCollaborativeFilteringEngine(neighbourhood_size=k),
                )
                for kv in [10, 20, 30, 50, 75, 100, 150, 200]
            ],
        ),
        (
            "S3",
            "S3_density_sweep.csv",
            [
                (
                    {"training_share_x": x_frac, "model": m_name},
                    x_frac,
                    m_key,
                    fac,
                )
                for x_frac in [0.2, 0.3, 0.5, 0.8, 0.9]
                for m_name, m_key, fac in [
                    (
                        "Item-Based (Adj. Cosine, k=30)",
                        item_default_key,
                        lambda: ItemBasedCollaborativeFilteringEngine(),
                    ),
                    (
                        "User-Based (Pearson, k=30, n/50)",
                        user_default_key,
                        lambda: UserBasedCollaborativeFilteringEngine(),
                    ),
                    (
                        "User-Based (Pearson, k=30, No Sig.)",
                        "user_h2_pearson_none",
                        lambda: UserBasedCollaborativeFilteringEngine(
                            significance_weighting="none"
                        ),
                    ),
                    (
                        "Bias-from-Mean Baseline",
                        bias_default_key,
                        lambda: NonPersonalizedBaselineRecommender("bias_from_mean"),
                    ),
                ]
            ],
        ),
        (
            "S4",
            "S4_model_size.csv",
            [
                (
                    {"model_size_l": "All" if lv is None else str(lv)},
                    0.8,
                    item_default_key if lv is None else f"item_s4_l{lv}",
                    lambda l=lv: ItemBasedCollaborativeFilteringEngine(model_size=l),
                )
                for lv in [25, 50, 75, 100, 150, 200, None]
            ],
        ),
    ]


def run_spec_table(
    ratings_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    split_cache: Dict[
        Tuple[float, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    variants: Iterable[Tuple[Dict[str, object], float, Optional[str], Callable[[], object]]],
    result_cache: Optional[Dict[Tuple[str, float], Dict[str, float]]] = None,
    output_csv: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Evaluate a sequence of `(metadata_dict, training_fraction, cache_key, model_factory)`
    variants across `SEEDS`, using `result_cache` to avoid duplicate evaluations.
    """
    rows: List[dict] = []
    for metadata, train_frac, cache_key, factory in variants:
        key = (cache_key, train_frac) if cache_key is not None else None
        if result_cache is not None and key is not None and key in result_cache:
            metrics = result_cache[key]
        else:
            metrics = evaluate_model_across_seeds(
                ratings_df=ratings_df,
                num_users=num_users,
                num_items=num_items,
                model_factory=factory,
                training_fraction=train_frac,
                seeds=SEEDS,
                precomputed_splits=split_cache,
            )
            if result_cache is not None and key is not None:
                result_cache[key] = metrics
        rows.append({**metadata, **metrics})

    df = pd.DataFrame(rows)
    if output_csv is not None:
        df.to_csv(output_csv, index=False)
    return df


def run_internal_validation_tuning(
    ratings_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    seed: int = 1,
) -> pd.DataFrame:
    """
    Select hyperparameters (`k`, `tau`, `l`) on an internal 80/20 validation split
    of the 80% training set (`seed=1`) so the test set is never touched for tuning.
    """
    user_id_to_idx, item_id_to_idx = build_id_mappings(ratings_df)
    outer_train_df, _ = create_random_train_test_split(
        ratings_df, training_fraction=0.8, random_seed=seed
    )
    inner_train_df, val_df = create_random_train_test_split(
        outer_train_df, training_fraction=0.8, random_seed=seed
    )

    inner_matrix = build_zero_indexed_rating_matrix(
        inner_train_df,
        num_users=num_users,
        num_items=num_items,
        user_id_to_idx=user_id_to_idx,
        item_id_to_idx=item_id_to_idx,
    )
    val_u = val_df["user_id"].map(user_id_to_idx).to_numpy(dtype=np.int32)
    val_i = val_df["item_id"].map(item_id_to_idx).to_numpy(dtype=np.int32)
    val_r = val_df["rating"].to_numpy(dtype=np.float64)

    candidates = [
        ("User-kNN best-n", f"k={kv}", UserBasedCollaborativeFilteringEngine(neighbourhood_size=kv))
        for kv in [10, 20, 30, 50, 100]
    ] + [
        (
            "User-kNN threshold",
            f"|w|>{t:.1f}",
            UserBasedCollaborativeFilteringEngine(neighbour_selection="threshold", similarity_threshold=t),
        )
        for t in [0.1, 0.2, 0.3]
    ] + [
        ("Item-kNN k", f"k={kv}", ItemBasedCollaborativeFilteringEngine(neighbourhood_size=kv))
        for kv in [10, 20, 30, 50, 100]
    ] + [
        ("Item-kNN model size", f"l={lv}", ItemBasedCollaborativeFilteringEngine(model_size=lv))
        for lv in [25, 50, 100, 200]
    ]

    rows: List[dict] = []
    for family, param_label, model in candidates:
        model.fit(inner_matrix)
        preds = model.predict_batch(val_u, val_i)
        res = evaluate_recommender_predictions(val_r, preds)
        rows.append(
            {
                "family": family,
                "parameter": param_label,
                "val_mae": res.mae,
                "val_rmse": res.rmse,
                "val_coverage_percent": res.coverage_percent,
            }
        )
    return pd.DataFrame(rows)


def analyze_s4_coverage_loss(
    ratings_df: pd.DataFrame,
    num_users: int,
    num_items: int,
    model_size_l: int = 25,
    seed: int = 1,
) -> Dict[str, object]:
    """
    Diagnose which test pairs become uncovered when Item-kNN is pruned to `model_size=l`.
    """
    user_id_to_idx, item_id_to_idx = build_id_mappings(ratings_df)
    train_df, test_df = create_random_train_test_split(
        ratings_df, training_fraction=0.8, random_seed=seed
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

    model = ItemBasedCollaborativeFilteringEngine(model_size=model_size_l).fit(train_matrix)
    preds = model.predict_batch(test_u, test_i)
    uncovered = np.isnan(preds)

    rated_mask = ~np.isnan(train_matrix)
    item_support = rated_mask.sum(axis=0)
    user_support = rated_mask.sum(axis=1)

    uncov_item_sup = item_support[test_i[uncovered]]
    cov_item_sup = item_support[test_i[~uncovered]]
    uncov_user_sup = user_support[test_u[uncovered]]
    cov_user_sup = user_support[test_u[~uncovered]]

    return {
        "seed": seed,
        "model_size_l": model_size_l,
        "total_test_pairs": int(len(preds)),
        "uncovered_pairs": int(uncovered.sum()),
        "uncovered_percent": float(100.0 * uncovered.mean()),
        "uncovered_zero_train_item_support": int((uncov_item_sup == 0).sum()),
        "uncovered_item_support_le_5": int((uncov_item_sup <= 5).sum()),
        "uncovered_item_support_le_20": int((uncov_item_sup <= 20).sum()),
        "uncovered_item_support_median": float(np.median(uncov_item_sup)) if len(uncov_item_sup) > 0 else float("nan"),
        "covered_item_support_median": float(np.median(cov_item_sup)) if len(cov_item_sup) > 0 else float("nan"),
        "uncovered_user_support_median": float(np.median(uncov_user_sup)) if len(uncov_user_sup) > 0 else float("nan"),
        "covered_user_support_median": float(np.median(cov_user_sup)) if len(cov_user_sup) > 0 else float("nan"),
    }


def run_all_project_experiments(
    data_dir: str | Path = "data",
    results_dir: str | Path = "results",
) -> Dict[str, pd.DataFrame]:
    """Run the data audit, all 9 experiments + ablations, validation check, and S4 diagnostic."""
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)

    extracted_dir = download_and_extract_movielens_100k(data_dir)
    raw_ratings_df, _ = load_movielens_ratings_and_movies(extracted_dir)
    ratings_df, dup_count, oor_count = clean_and_audit_ratings_dataframe(raw_ratings_df)
    stats = compute_dataset_summary_statistics(ratings_df, dup_count, oor_count)

    with open(results_path / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(stats.__dict__, f, indent=2)

    print(
        f"[Dataset] {stats.num_users} users, {stats.num_items} items, "
        f"{stats.num_ratings} ratings, sparsity={stats.matrix_sparsity_percent:.2f}%"
    )

    n_users, n_items = stats.num_users, stats.num_items
    split_cache: Dict[
        Tuple[float, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = {}
    result_cache: Dict[Tuple[str, float], Dict[str, float]] = {}

    tables: Dict[str, pd.DataFrame] = {}
    for exp_id, csv_name, variants in build_experiment_specs():
        tables[exp_id] = run_spec_table(
            ratings_df=ratings_df,
            num_users=n_users,
            num_items=n_items,
            split_cache=split_cache,
            variants=variants,
            result_cache=result_cache,
            output_csv=results_path / csv_name,
        )

    val_df = run_internal_validation_tuning(ratings_df, n_users, n_items, seed=1)
    val_df.to_csv(results_path / "validation_tuning.csv", index=False)
    tables["validation_tuning"] = val_df

    s4_diag = analyze_s4_coverage_loss(ratings_df, n_users, n_items, model_size_l=25, seed=1)
    with open(results_path / "S4_coverage_analysis.json", "w", encoding="utf-8") as f:
        json.dump(s4_diag, f, indent=2)

    return tables


if __name__ == "__main__":
    all_tables = run_all_project_experiments()
    for exp_id, df in all_tables.items():
        print(f"\n=== {exp_id} ===")
        print(df.to_string(index=False))
