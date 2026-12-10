"""
Notebook Builder (`build_notebook.py`).

Generates `notebook.ipynb` directly from the project's modular Python files
(`data_pipeline.py`, `baselines.py`, `user_knn.py`, `item_knn.py`, `evaluation.py`)
so there is zero code duplication and `notebook.ipynb` remains 100% self-contained
for Google Colab and fresh Jupyter runtimes.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf


LOCAL_IMPORT_PATTERN = re.compile(
    r"^(?:from\s+(?:data_pipeline|baselines|user_knn|item_knn|evaluation|run_all_experiments)\s+import\s+[\s\S]*?\)|"
    r"from\s+(?:data_pipeline|baselines|user_knn|item_knn|evaluation|run_all_experiments)\s+import\s+[^\n]+)\n?",
    flags=re.MULTILINE,
)


def _read_module_source_for_notebook(module_path: str | Path) -> str:
    """Read a `.py` module and strip local sibling imports for standalone notebook use."""
    source = Path(module_path).read_text(encoding="utf-8")
    source = LOCAL_IMPORT_PATTERN.sub("", source)
    return source.strip()


def _read_plotting_helpers_for_notebook(module_path: str | Path = "generate_figures.py") -> str:
    """Read reusable plotting functions from `generate_figures.py` for standalone notebook use."""
    source = Path(module_path).read_text(encoding="utf-8")
    source = LOCAL_IMPORT_PATTERN.sub("", source)
    marker = "\ndef generate_all_project_figures("
    if marker in source:
        source = source.split(marker, 1)[0]
    return source.strip()


def _read_experiment_helpers_for_notebook(module_path: str | Path = "run_all_experiments.py") -> str:
    """Read shared experiment specs and runners from `run_all_experiments.py`."""
    source = Path(module_path).read_text(encoding="utf-8")
    source = LOCAL_IMPORT_PATTERN.sub("", source)
    marker = "\ndef run_all_project_experiments("
    if marker in source:
        source = source.split(marker, 1)[0]
    return source.strip()


def make_notebook() -> nbf.NotebookNode:
    """Assemble the complete 7-stage, 9-experiment self-contained notebook."""
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # ------------------------------------------------------------------
    # Header & Environment Setup
    # ------------------------------------------------------------------
    md(
        """
# Reproduce Two Classic Collaborative-Filtering Papers on MovieLens-100K

**Course:** Data Acquisition and Processing — Term Project  
**Authors:** `[Student 1 Name]` (Student No: `[Student 1 Number]`) & `[Student 2 Name]` (Student No: `[Student 2 Number]`)  
**Papers Reproduced:**
1. **Herlocker, Konstan, Borchers & Riedl (SIGIR 1999)** — *"An Algorithmic Framework for Performing Collaborative Filtering"*
2. **Sarwar, Karypis, Konstan & Riedl (WWW 2001)** — *"Item-Based Collaborative Filtering Recommendation Algorithms"*

This notebook is **completely self-contained** and runs top-to-bottom on a fresh runtime (including Google Colab). It implements all collaborative filtering engines from scratch using **NumPy** and **pandas**, evaluates every configuration across **three random seeds (1, 2, 3)**, and reports **MAE**, **RMSE**, and **Coverage (%)** alongside direct comparisons with the original papers.
        """
    )

    code(
        """
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SEEDS = (1, 2, 3)
print("NumPy:", np.__version__, "| pandas:", pd.__version__)
        """
    )

    # ------------------------------------------------------------------
    # Stage 1-3: Acquire, Understand, Clean (from data_pipeline.py)
    # ------------------------------------------------------------------
    md(
        """
## Stage 1–3 · Acquire, Understand, and Clean

- **Stage 1 (Acquire):** Download `ml-100k.zip` directly from GroupLens if not already cached and load `u.data` (ratings) and `u.item` (movie titles).
- **Stage 2 (Understand):** Compute sparsity, rating distribution, and per-user / per-film rating counts.
- **Stage 3 (Clean):** Audit for missing values, duplicate `(user_id, item_id)` pairs, and impossible ratings outside `[1, 5]`, while **keeping all unrated entries strictly as `np.nan` (never 0-filled)**.
        """
    )
    code(_read_module_source_for_notebook("data_pipeline.py"))
    code(_read_plotting_helpers_for_notebook("generate_figures.py"))
    code(
        """
dataset_dir = download_and_extract_movielens_100k("data")
raw_ratings_df, movies_df = load_movielens_ratings_and_movies(dataset_dir)
ratings_df, dup_count, oor_count = clean_and_audit_ratings_dataframe(raw_ratings_df)
stats = compute_dataset_summary_statistics(ratings_df, dup_count, oor_count)

num_users, num_items = stats.num_users, stats.num_items
print(f"Duplicates removed: {stats.duplicate_rows_found} | Out-of-range removed: {stats.out_of_range_rows_found}")
print(f"Users: {num_users} | Films: {num_items} | Ratings: {stats.num_ratings:,}")
print(f"Matrix Sparsity: {stats.matrix_sparsity_percent:.2f}% | Global Mean: {stats.global_mean_rating:.4f} ± {stats.global_std_rating:.4f}")

plot_movielens_eda(ratings_df, save_path="figures/fig0_eda.png", show=True)
        """
    )

    # ------------------------------------------------------------------
    # Stage 4-6: Transform, Reduce, Recommend
    # ------------------------------------------------------------------
    md(
        """
## Stage 4–6 · Transform, Reduce, and Recommend

- **Stage 4 (Transform):** User-mean centering, z-score standardization, and $n/50$ significance weighting.
- **Stage 5 (Reduce):** Model-size pruning ($l$ most similar items per film in `ItemBasedCollaborativeFilteringEngine`).
- **Stage 6 (Recommend):** Tunable User-$k$NN (Herlocker et al. 1999), Item-$k$NN (Sarwar et al. 2001), and the three non-personalized baselines, demonstrated with Top-10 recommendations for User 1.
        """
    )
    code(_read_module_source_for_notebook("baselines.py"))
    code(_read_module_source_for_notebook("user_knn.py"))
    code(_read_module_source_for_notebook("item_knn.py"))
    code(
        """
# Stage 6 Demonstration: Top-10 Recommendations for Example User (user_id = 1) on Seed 1
user_id_to_idx, item_id_to_idx = build_id_mappings(ratings_df)
idx_to_item_id = {idx: iid for iid, idx in item_id_to_idx.items()}
train_demo, _ = create_random_train_test_split(ratings_df, 0.8, random_seed=1)
M_demo = build_zero_indexed_rating_matrix(
    train_demo, num_users, num_items, user_id_to_idx=user_id_to_idx, item_id_to_idx=item_id_to_idx
)
title_lookup = dict(zip(movies_df["item_id"], movies_df["title"]))

user_demo = UserBasedCollaborativeFilteringEngine().fit(M_demo)
item_demo = ItemBasedCollaborativeFilteringEngine().fit(M_demo)

demo_user_idx = user_id_to_idx[1]
print("Top-10 Recommendations for User 1 (User-Based kNN):")
for rank, (item_idx, score) in enumerate(user_demo.recommend_top_n_for_user(demo_user_idx, top_n=10), 1):
    print(f"  {rank:2d}. {title_lookup.get(idx_to_item_id[item_idx], 'Unknown'):45s} (pred = {score:.3f})")

print("\\nTop-10 Recommendations for User 1 (Item-Based kNN):")
for rank, (item_idx, score) in enumerate(item_demo.recommend_top_n_for_user(demo_user_idx, top_n=10), 1):
    print(f"  {rank:2d}. {title_lookup.get(idx_to_item_id[item_idx], 'Unknown'):45s} (pred = {score:.3f})")
        """
    )

    # ------------------------------------------------------------------
    # Stage 7: Evaluation Harness & All 9 Experiments (shared from run_all_experiments.py)
    # ------------------------------------------------------------------
    md(
        """
## Stage 7 · Evaluate: Multi-Seed Evaluation Harness and Experiments H1–H5 & S1–S4

We reuse the exact `build_experiment_specs()` and `run_spec_table()` definitions from `run_all_experiments.py` (with `(model_key, x)` result caching), plus:
- **Spearman note:** `UserBasedCollaborativeFilteringEngine` computes Spearman ranks once per user across all of that user's training ratings rather than re-ranking per co-rated pair.
- **Internal validation split:** Hyperparameters (`k`, `tau`, `l`) are checked on an 80/20 split of the training set (`seed=1`) without touching the test set.
- **S3 control & S1 norm ablation:** Includes `significance_weighting="none"` in S3 and `full` vs `corated` norms in S1.
        """
    )
    code(_read_module_source_for_notebook("evaluation.py"))
    code(_read_experiment_helpers_for_notebook("run_all_experiments.py"))
    code(
        """
split_cache = {}
result_cache = {}
specs = {
    exp_id: variants
    for exp_id, _, variants in build_experiment_specs()
}

def run_exp(exp_id):
    df = run_spec_table(
        ratings_df=ratings_df,
        num_users=num_users,
        num_items=num_items,
        split_cache=split_cache,
        variants=specs[exp_id],
        result_cache=result_cache,
    )
    print(f"=== {exp_id} ===")
    display(df.round(4))
    return df

# H1 & H2
h1_df = run_exp("H1")
h2_df = run_exp("H2")
plot_bar_with_error_bars(
    h1_df,
    x_col="similarity",
    title="H1: User Similarity Metric Comparison (k=30, n/50, dev-from-mean)",
    xlabel="Similarity Function",
    save_path="figures/fig_H1_user_similarity.png",
    show=True,
)
plot_bar_with_error_bars(
    h2_df,
    x_col="similarity",
    hue_col="significance_weighting",
    legend_title="Significance Weighting",
    title="H2: Effect of Significance Weighting (None vs n/50)",
    xlabel="Similarity Function",
    save_path="figures/fig_H2_significance_weighting.png",
    show=True,
)
        """
    )
    code(
        """
# H3a & H3b
h3_bestn_df = run_exp("H3_best_n")
h3_thresh_df = run_exp("H3_threshold")
plot_dual_axis_mae_and_coverage(
    h3_bestn_df,
    x_col="parameter",
    title="H3a: Best-n Neighbourhood Size Sweep (MAE & Coverage)",
    xlabel="Neighbourhood Size k",
    save_path="figures/fig_H3a_best_n.png",
    show=True,
)
plot_dual_axis_mae_and_coverage(
    h3_thresh_df,
    x_col="parameter",
    title="H3b: Weight Threshold Sweep (MAE & Coverage)",
    xlabel="Similarity Threshold",
    save_path="figures/fig_H3b_threshold.png",
    show=True,
)
        """
    )
    code(
        """
# H4 & H5
h4_df = run_exp("H4")
h5_df = run_exp("H5")
plot_bar_with_error_bars(
    h4_df,
    x_col="normalization",
    title="H4: Rating Normalization Comparison (User-Based kNN)",
    xlabel="Normalization Strategy",
    save_path="figures/fig_H4_normalization.png",
    show=True,
)
plot_bar_with_error_bars(
    h5_df,
    x_col="baseline",
    title="H5: Non-Personalized Baselines (x = 0.8)",
    xlabel="Baseline Model",
    save_path="figures/fig_H5_baselines.png",
    show=True,
)
        """
    )
    code(
        """
# S1, S1_norm & S2
s1_df = run_exp("S1")
s1_norm_df = run_exp("S1_norm")
s2_df = run_exp("S2")
plot_bar_with_error_bars(
    s1_df,
    x_col="similarity",
    title="S1: Item-Item Similarity Comparison (k=30)",
    xlabel="Item Similarity Function",
    save_path="figures/fig_S1_item_similarity.png",
    show=True,
)
plot_dual_axis_mae_and_coverage(
    s2_df,
    x_col="k",
    title="S2: Item Neighbourhood Size Sweep (Adjusted Cosine)",
    xlabel="Item Neighbourhood Size k",
    save_path="figures/fig_S2_item_neighbourhood.png",
    show=True,
)
        """
    )
    code(
        """
# S3 & S4
s3_df = run_exp("S3")
s4_df = run_exp("S4")
plot_multi_line_comparison(
    s3_df,
    x_col="training_share_x",
    series_col="model",
    title="S3: Item-Based vs User-Based CF Across Training Density x",
    xlabel="Training Share x",
    save_path="figures/fig_S3_density_sweep.png",
    show=True,
)
plot_dual_axis_mae_and_coverage(
    s4_df,
    x_col="model_size_l",
    title="S4: Item Model Size l Sweep (MAE & Coverage)",
    xlabel="Model Size l (Top-l Similar Items Retained per Item)",
    save_path="figures/fig_S4_model_size.png",
    show=True,
)

# Internal validation check & S4 l=25 coverage diagnostic
val_df = run_internal_validation_tuning(ratings_df, num_users, num_items, seed=1)
print("=== Internal Validation Split Tuning (Seed 1, 80/20 of Train) ===")
display(val_df.round(4))

s4_diag = analyze_s4_coverage_loss(ratings_df, num_users, num_items, model_size_l=25, seed=1)
print("=== S4 Coverage Loss Diagnostic (l=25, Seed 1) ===")
print(s4_diag)
        """
    )

    nb["cells"] = cells
    return nb


if __name__ == "__main__":
    notebook = make_notebook()
    out_path = Path("notebook.ipynb")
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(notebook, f)
    print(f"Wrote {out_path} with {len(notebook['cells'])} cells.")
