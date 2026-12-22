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


SRC_DIR = Path(__file__).resolve().parent


def _resolve_src_file(module_path: str | Path) -> Path:
    path = Path(module_path)
    if not path.is_absolute() and not path.exists():
        candidate = SRC_DIR / path
        if candidate.exists():
            return candidate
    return path


def _read_module_source_for_notebook(module_path: str | Path) -> str:
    """Read a `.py` module and strip local sibling imports for standalone notebook use."""
    source = _resolve_src_file(module_path).read_text(encoding="utf-8")
    source = LOCAL_IMPORT_PATTERN.sub("", source)
    return source.strip()


def _read_plotting_helpers_for_notebook(module_path: str | Path = "generate_figures.py") -> str:
    """Read reusable plotting functions from `generate_figures.py` for standalone notebook use."""
    source = _resolve_src_file(module_path).read_text(encoding="utf-8")
    source = LOCAL_IMPORT_PATTERN.sub("", source)
    marker = "\ndef generate_all_project_figures("
    if marker in source:
        source = source.split(marker, 1)[0]
    return source.strip()


def _read_experiment_helpers_for_notebook(module_path: str | Path = "run_all_experiments.py") -> str:
    """Read shared experiment specs and runners from `run_all_experiments.py`."""
    source = _resolve_src_file(module_path).read_text(encoding="utf-8")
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
print(
    f"Files loaded: u.data ({len(raw_ratings_df):,} rows, {(dataset_dir / 'u.data').stat().st_size / 1024:.1f} KB) | "
    f"u.item ({len(movies_df):,} rows, {(dataset_dir / 'u.item').stat().st_size / 1024:.1f} KB)"
)
ratings_df, dup_count, oor_count = clean_and_audit_ratings_dataframe(raw_ratings_df)
stats = compute_dataset_summary_statistics(ratings_df, dup_count, oor_count)

num_users, num_items = stats.num_users, stats.num_items
print(f"Duplicates removed: {stats.duplicate_rows_found} | Out-of-range removed: {stats.out_of_range_rows_found}")
print(f"Users: {num_users} | Films: {num_items} | Ratings: {stats.num_ratings:,}")
print(f"Matrix Sparsity: {stats.matrix_sparsity_percent:.2f}% | Global Mean: {stats.global_mean_rating:.4f} ± {stats.global_std_rating:.4f}")
print(f"Ratings per user (min / median / max): {stats.min_ratings_per_user} / {stats.median_ratings_per_user:.0f} / {stats.max_ratings_per_user}")
print(f"Ratings per film (min / median / max): {stats.min_ratings_per_item} / {stats.median_ratings_per_item:.0f} / {stats.max_ratings_per_item}")
print(f"Rating distribution (1-5 stars): {stats.rating_value_counts}")

plot_movielens_eda(ratings_df, save_path="figures/fig0_eda.png", show=True)
        """
    )

    # ------------------------------------------------------------------
    # Stage 4-6: Transform, Reduce, Recommend
    # ------------------------------------------------------------------
    md(
        r"""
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
print(f"Missing entries in M_demo kept as NaN: {np.isnan(M_demo).sum():,} / {M_demo.size:,} ({100.0 * np.isnan(M_demo).mean():.2f}%)")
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
- **Co-rated Spearman:** `UserBasedCollaborativeFilteringEngine` computes Spearman ranks and rank means strictly over co-rated items per user pair (Herlocker et al. 1999, Eq. 3).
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

# H1: User Similarity
h1_df = run_exp("H1")
plot_bar_with_error_bars(
    h1_df,
    x_col="similarity",
    title="H1: User Similarity Metric Comparison (k=30, n/50, dev-from-mean)",
    xlabel="Similarity Function",
    save_path="figures/fig_H1_user_similarity.png",
    show=True,
)
        """
    )
    md(
        """
### H1 · User Similarity — Findings & Comparison

- **Paper's finding (Herlocker et al., 1999):** Spearman rank correlation performs on par with Pearson correlation (0.7678 vs. 0.7687 MAE with best-50), and both outperform vector cosine similarity.
- **Our finding:** Pearson (`0.7290 ± 0.0017`, `99.82%` cov.) and Spearman (`0.7331 ± 0.0013`, `99.82%` cov.) perform very similarly, and both clearly beat Raw Cosine (`0.7397 ± 0.0000`, `99.82%` cov.).
- **Why they agree:** Discrete 1–5 star ratings contain many tied ranks, so Spearman captures essentially the same monotonic agreement as Pearson, while Raw Cosine lacks user-mean centering and therefore suffers from user rating-scale bias.
        """
    )
    code(
        """
# H2: Significance Weighting
h2_df = run_exp("H2")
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
    md(
        r"""
### H2 · Significance Weighting — Findings & Comparison

- **Paper's finding (Herlocker et al., 1999):** Multiplying correlations by $n/50$ when $|I_{a,u}| < 50$ produces a large accuracy gain — larger than switching similarity metrics.
- **Our finding:** $n/50$ reduces Pearson MAE by `0.0184` (`0.7474 -> 0.7290`) and Spearman MAE by `0.0210` (`0.7542 -> 0.7331`, both at `99.82%` cov.), nearly double H1's `0.0107` gap; however, it slightly hurts Raw Cosine (`0.7365 -> 0.7397`).
- **Why they agree/differ:** For Pearson and Spearman, $n/50$ successfully down-weights spurious $\pm 1.0$ correlations from tiny overlaps; for Raw Cosine, the full-vector L2 norm denominator already shrinks small-overlap weights, so multiplying by $n/50$ double-penalizes them.
        """
    )
    code(
        """
# H3a & H3b: Neighbour Selection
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
    md(
        r"""
### H3 · Neighbour Selection (Best-$n$ vs. Thresholding) — Findings & Comparison

- **Paper's finding (Herlocker et al., 1999):** *Best-$n$* wins overall by maintaining high coverage (`99.8%`), whereas high correlation thresholds (`|w| > 0.5`) lose most coverage (`19.6%`).
- **Our finding:** *Best-$n$* keeps coverage at `99.82%` and reaches its best MAE at $k=30$ (`0.7290 ± 0.0017`), whereas thresholding collapses coverage from `99.82%` (`|w|>0.0`) to `34.14%` (`|w|>0.5`) while MAE worsens to `0.7802`.
- **Why they agree:** Fixed-$k$ selection guarantees enough neighbours whenever any correlated rater exists, while strict similarity cutoffs leave many target pairs with zero or only 1–2 surviving neighbours (especially under $n/50$ shrinkage).
        """
    )
    code(
        """
# H4: Rating Normalization
h4_df = run_exp("H4")
plot_bar_with_error_bars(
    h4_df,
    x_col="normalization",
    title="H4: Rating Normalization Comparison (User-Based kNN)",
    xlabel="Normalization Strategy",
    save_path="figures/fig_H4_normalization.png",
    show=True,
)
        """
    )
    md(
        """
### H4 · Rating Normalization — Findings & Comparison

- **Paper's finding (Herlocker et al., 1999):** Deviation-from-mean (`0.7657`) vastly outperforms unnormalized weighted average (`1.1628`), while z-score (`0.7603`) adds little extra gain.
- **Our finding:** Deviation-from-mean (`0.7290 ± 0.0017`) cuts MAE by `0.3210` over unnormalized weighted average (`1.0500 ± 0.0053`), and z-score (`0.7251 ± 0.0014`) improves by only `0.0039` (all `99.82%` cov.).
- **Why they agree:** Removing user mean offsets prevents harsh/generous rating baselines and negative Pearson weights from distorting raw predictions, while z-score variance scaling adds minimal benefit on a narrow 1–5 scale.
        """
    )
    code(
        """
# H5: Non-Personalized Baselines
h5_df = run_exp("H5")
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
    md(
        r"""
### H5 · Non-Personalized Baselines — Findings & Comparison

- **Paper's finding (Herlocker et al., 1999):** Bias-from-mean (`0.7982`) clearly beats item average (`0.8277`).
- **Our finding:** Bias-from-mean reaches `0.7576 ± 0.0006` MAE (`100%` cov.), beating Item Mean (`0.8178 ± 0.0006`) by `0.0602` and Global Mean (`0.9494 ± 0.0009`) by `0.1918`.
- **Why they agree:** Accounting for each active user's personal rating baseline ($\bar{r}_a$) plus the item's average deviation removes systematic user generosity/severity bias that item averages ignore.
        """
    )
    code(
        """
# S1 & S1_norm: Item Similarity
s1_df = run_exp("S1")
s1_norm_df = run_exp("S1_norm")
plot_bar_with_error_bars(
    s1_df,
    x_col="similarity",
    title="S1: Item-Item Similarity Comparison (k=30)",
    xlabel="Item Similarity Function",
    save_path="figures/fig_S1_item_similarity.png",
    show=True,
)
        """
    )
    md(
        r"""
### S1 · Item Similarity — Findings & Comparison

- **Paper's finding (Sarwar et al., 2001):** Adjusted cosine clearly outperforms pure cosine and item-mean Pearson correlation.
- **Our finding:** Adjusted cosine (`0.7302 ± 0.0020`, `99.82%` cov.) beats Pure Cosine (`0.7701 ± 0.0026`, `99.82%` cov.) by `0.0400` and Co-rated Item Pearson (`0.8389 ± 0.0004`, `99.51%` cov.) by `0.1087`; our norm ablation also shows full-vector norms (`0.7302`) outperform co-rated-only norms (`0.7611`).
- **Why they agree:** Subtracting each user's average rating ($\bar{r}_u$) removes user-leniency differences before comparing item columns, whereas pure cosine and item-centered Pearson leave user-scale bias intact.
        """
    )
    code(
        """
# S2: Item Neighbourhood Size
s2_df = run_exp("S2")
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
    md(
        r"""
### S2 · Item Neighbourhood Size — Findings & Comparison

- **Paper's finding (Sarwar et al., 2001):** Weighted-sum Item-$k$NN improves up to $k \approx 30$ and then stays flat.
- **Our finding:** MAE reaches its minimum at $k=20$ (`0.7286 ± 0.0015`) and $k=30$ (`0.7302 ± 0.0020`), then drifts gently upward to `0.7390` at $k=200$ (`99.82%` cov. throughout).
- **Why they mostly agree:** Most predictive signal comes from the top 20–30 positively similar items; adding more weakly similar items beyond $k=30$ introduces mild noise into the uncentered weighted sum.
        """
    )
    code(
        """
# S3: Item vs User Across Density
s3_df = run_exp("S3")
plot_multi_line_comparison(
    s3_df,
    x_col="training_share_x",
    series_col="model",
    coverage_col="coverage_mean",
    coverage_err_col="coverage_std",
    title="S3: Item-Based vs User-Based CF Across Training Density x (MAE & Coverage)",
    xlabel="Training Share x",
    save_path="figures/fig_S3_density_sweep.png",
    show=True,
)
        """
    )
    md(
        r"""
### S3 · Item vs. User Across Density — Findings & Comparison

- **Paper's finding (Sarwar et al., 2001):** Item-based CF outperforms user-based CF at every training density $x \in \{0.2, 0.3, 0.5, 0.8, 0.9\}$.
- **Our finding (Does NOT hold vs. tuned User-$k$NN):** Against Herlocker's $n/50$-weighted User-$k$NN, Item-$k$NN is worse at $x \le 0.5$ (`0.8452` [`96.82%` cov.] vs. `0.8402` [`94.72%` cov.] at `0.2`; `0.7613` [`99.60%` cov.] vs. `0.7520` [`99.61%` cov.] at `0.5`), tied within seed noise at $x=0.8$ (`0.7302` vs. `0.7290`, both `99.82%` cov.) and at $x=0.9$ (`0.7219 ± 0.0060` vs. `0.7231 ± 0.0019`, both `99.86%` cov.); moreover, Bias-from-Mean (`100%` cov.) beats both $k$NN engines at $x \le 0.3$. Removing $n/50$ from User-$k$NN flips the winner so Item-$k$NN wins at every $x$.
- **Why they differ:** Sarwar et al.'s user-based benchmark did not apply Herlocker's $n/50$ significance weighting; when $n/50$ is present, User-$k$NN suppresses noisy sparse-overlap correlations while Item-$k$NN's uncentered weighted sum suffers on sparse user histories.
        """
    )
    code(
        """
# S4: Model Size & Coverage Diagnostic
s4_df = run_exp("S4")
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
import json
print(json.dumps(s4_diag, indent=2))
        """
    )
    md(
        r"""
### S4 · Model Size $l$ — Findings & Comparison

- **Paper's finding (Sarwar et al., 2001):** Retaining only a small model size ($l=25$ or $50$) achieves nearly the same MAE as the full item-item matrix.
- **Our finding (Partial):** At $l=25$, MAE increases by `0.0271` (`0.7572` vs. `0.7302` for All; note that with default $k=30$, at most $25$ neighbours are available at $l=25$, slightly relaxing Sarwar et al.'s $k < l$ convention) and **coverage drops sharply from `99.82%` to `86.65%`** (`94.95%` at $l=50$); by $l=100\text{--}150$, coverage recovers above `98.6%` (`0.7330\text{--}0.7383` MAE).
- **Why they differ:** Sarwar et al. did not report coverage alongside MAE; our seed-1 diagnostic shows that only `40` of `2,653` uncovered pairs at $l=25$ are cold items, while the rest occur because moderately active users (median `81` ratings) have zero overlap with a film's top-25 neighbours.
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
