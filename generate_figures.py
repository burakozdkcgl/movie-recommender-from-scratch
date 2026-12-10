"""
Standalone Figure Generator (`generate_figures.py`).

Contains reusable publication-quality matplotlib plotting functions and
reads precomputed experiment tables from `results/*.csv` (plus cleaned
MovieLens-100K ratings for EDA) to generate all 11 charts in `figures/`.
Completely decoupled from `run_all_experiments.py` so plot styling can be
iterated in seconds without re-running the 3-seed experiments.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_pipeline import (
    clean_and_audit_ratings_dataframe,
    download_and_extract_movielens_100k,
    load_movielens_ratings_and_movies,
)


def configure_publication_plot_style() -> None:
    """Apply clean matplotlib defaults suitable for both notebooks and LaTeX figures."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_movielens_eda(
    ratings_df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Create a 3-panel EDA figure:
    (a) Rating value distribution (1 to 5 stars)
    (b) Ratings per user histogram
    (c) Ratings per film histogram (long-tail distribution)
    """
    configure_publication_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))

    counts = ratings_df["rating"].astype(int).value_counts().sort_index()
    axes[0].bar(counts.index, counts.values, color="#2b5c8f", edgecolor="white", width=0.65)
    axes[0].set_title("(a) Rating Distribution")
    axes[0].set_xlabel("Star Rating")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks([1, 2, 3, 4, 5])
    axes[0].set_ylim(0, counts.max() * 1.12)
    for x, y in zip(counts.index, counts.values):
        axes[0].text(x, y + 600, f"{y/1000:.1f}k", ha="center", va="bottom", fontsize=8)

    user_counts = ratings_df.groupby("user_id")["rating"].count().to_numpy()
    axes[1].hist(user_counts, bins=35, color="#3b8ea5", edgecolor="white")
    med_u = float(np.median(user_counts))
    axes[1].axvline(med_u, color="#d1495b", linestyle="--", linewidth=1.5, label=f"Median = {med_u:.0f}")
    axes[1].set_title("(b) Ratings per User (943 users)")
    axes[1].set_xlabel("Number of Ratings")
    axes[1].set_ylabel("Users")
    axes[1].legend()

    item_counts = ratings_df.groupby("item_id")["rating"].count().to_numpy()
    axes[2].hist(item_counts, bins=35, color="#edae49", edgecolor="white")
    med_i = float(np.median(item_counts))
    axes[2].axvline(med_i, color="#d1495b", linestyle="--", linewidth=1.5, label=f"Median = {med_i:.0f}")
    axes[2].set_title("(c) Ratings per Film (1,682 films)")
    axes[2].set_xlabel("Number of Ratings")
    axes[2].set_ylabel("Films")
    axes[2].legend()

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_bar_with_error_bars(
    df: pd.DataFrame,
    x_col: str,
    y_col: str = "mae_mean",
    err_col: str = "mae_std",
    title: str = "",
    xlabel: str = "",
    ylabel: str = "MAE (3-seed mean ± std)",
    hue_col: Optional[str] = None,
    legend_title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot a grouped or simple bar chart with 3-seed error bars."""
    configure_publication_plot_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))

    if hue_col is None:
        x = np.arange(len(df))
        errs = df[err_col].fillna(0.0).to_numpy()
        bars = ax.bar(
            x,
            df[y_col],
            yerr=errs,
            capsize=4,
            color="#2b5c8f",
            edgecolor="white",
            width=0.55,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(df[x_col], rotation=12 if len(df) > 3 else 0)
        for bar, val, err in zip(bars, df[y_col], errs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + err + 0.004,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    else:
        groups = list(df[x_col].unique())
        hues = list(df[hue_col].unique())
        width = 0.72 / len(hues)
        x = np.arange(len(groups))
        palette = ["#2b5c8f", "#d1495b", "#3b8ea5", "#edae49"]
        for idx, h in enumerate(hues):
            sub = df[df[hue_col] == h].set_index(x_col).reindex(groups)
            errs = sub[err_col].fillna(0.0).to_numpy()
            offset = (idx - (len(hues) - 1) / 2) * width
            bars = ax.bar(
                x + offset,
                sub[y_col],
                yerr=errs,
                capsize=3,
                width=width,
                label=str(h),
                color=palette[idx % len(palette)],
                edgecolor="white",
            )
            for bar, val, err in zip(bars, sub[y_col], errs):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + err + 0.004,
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(groups)
        ax.legend(title=legend_title if legend_title is not None else hue_col)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    max_err = float(df[err_col].fillna(0.0).max()) if err_col in df else 0.0
    ymin = max(0.0, float(df[y_col].min()) - 0.04)
    ymax = float(df[y_col].max()) + max_err + 0.045
    ax.set_ylim(ymin, ymax)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_dual_axis_mae_and_coverage(
    df: pd.DataFrame,
    x_col: str,
    title: str,
    xlabel: str,
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot MAE (left y-axis) and Coverage % (right y-axis) across a sweep."""
    configure_publication_plot_style()
    fig, ax1 = plt.subplots(figsize=(7.2, 4.1))

    x_labels = [str(v) for v in df[x_col]]
    x_pos = np.arange(len(x_labels))

    line1 = ax1.errorbar(
        x_pos,
        df["mae_mean"],
        yerr=df["mae_std"],
        marker="o",
        linewidth=2,
        capsize=3,
        color="#2b5c8f",
        label="MAE (left axis)",
    )
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("MAE", color="#2b5c8f")
    ax1.tick_params(axis="y", labelcolor="#2b5c8f")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(x_labels, rotation=15 if len(x_labels) > 6 else 0)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    line2 = ax2.plot(
        x_pos,
        df["coverage_mean"],
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#d1495b",
        label="Coverage % (right axis)",
    )
    ax2.set_ylabel("Coverage (%)", color="#d1495b")
    ax2.tick_params(axis="y", labelcolor="#d1495b")

    cov_min = float(df["coverage_mean"].min())
    cov_max = float(df["coverage_mean"].max())
    if cov_min >= 95.0:
        # Flat high-coverage curve (e.g. H3a, S2): keep coverage near top and
        # place legend above the axes so neither curve nor markers are covered.
        ax2.set_ylim(max(95.0, cov_min - 2.5), 100.6)
        mae_min = float((df["mae_mean"] - df["mae_std"].fillna(0.0)).min())
        mae_max = float((df["mae_mean"] + df["mae_std"].fillna(0.0)).max())
        span = max(0.01, mae_max - mae_min)
        ax1.set_ylim(mae_min - 0.35 * span, mae_max + 0.30 * span)
    else:
        mae_min = float((df["mae_mean"] - df["mae_std"].fillna(0.0)).min())
        mae_max = float((df["mae_mean"] + df["mae_std"].fillna(0.0)).max())
        span = max(0.01, mae_max - mae_min)
        if cov_min >= 75.0:
            # Moderate coverage drop (e.g. S4): keep MAE and coverage curves separated.
            ax1.set_ylim(mae_min - 0.15 * span, mae_max + 0.45 * span)
            ax2.set_ylim(max(0.0, cov_min - 12.0), 104.0)
        else:
            # Steep coverage drop (e.g. H3b): lift MAE headroom and widen coverage range to avoid marker overlap.
            ax1.set_ylim(mae_min - 0.12 * span, mae_max + 0.55 * span)
            ax2.set_ylim(-5, 118)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(
        h1 + h2,
        l1 + l2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        framealpha=0.92,
    )
    ax1.set_title(title, pad=26)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def plot_multi_line_comparison(
    df: pd.DataFrame,
    x_col: str,
    series_col: str,
    y_col: str = "mae_mean",
    err_col: str = "mae_std",
    coverage_col: Optional[str] = None,
    coverage_err_col: Optional[str] = None,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "MAE (3-seed mean ± std)",
    save_path: Optional[str | Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot multiple series on a line chart (optionally with a side-by-side coverage panel)."""
    configure_publication_plot_style()
    x_ticks = sorted(df[x_col].unique())
    palette = ["#2b5c8f", "#d1495b", "#3b8ea5", "#edae49"]
    markers = ["o", "s", "^", "D"]

    if coverage_col is None:
        fig, ax = plt.subplots(figsize=(7.2, 4.1))
        for idx, name in enumerate(df[series_col].unique()):
            sub = df[df[series_col] == name]
            ax.errorbar(
                sub[x_col],
                sub[y_col],
                yerr=sub[err_col],
                marker=markers[idx % len(markers)],
                color=palette[idx % len(palette)],
                linewidth=2,
                capsize=3,
                label=str(name),
            )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_ticks)
        ax.legend()
    else:
        fig, (ax_mae, ax_cov) = plt.subplots(1, 2, figsize=(10.2, 4.1), sharex=True)
        cov_errs_present = coverage_err_col is not None and coverage_err_col in df.columns
        for idx, name in enumerate(df[series_col].unique()):
            sub = df[df[series_col] == name]
            kw = dict(
                marker=markers[idx % len(markers)],
                color=palette[idx % len(palette)],
                linewidth=2,
                capsize=3,
                label=str(name),
            )
            ax_mae.errorbar(sub[x_col], sub[y_col], yerr=sub[err_col], **kw)
            cov_err = sub[coverage_err_col] if cov_errs_present else None
            ax_cov.errorbar(sub[x_col], sub[coverage_col], yerr=cov_err, **kw)

        ax_mae.set_title("(a) MAE vs. Training Share x")
        ax_mae.set_xlabel(xlabel)
        ax_mae.set_ylabel(ylabel)
        ax_mae.set_xticks(x_ticks)

        ax_cov.set_title("(b) Coverage (%) vs. Training Share x")
        ax_cov.set_xlabel(xlabel)
        ax_cov.set_ylabel("Coverage (%)")
        ax_cov.set_xticks(x_ticks)
        cov_min = float(df[coverage_col].min())
        ax_cov.set_ylim(max(0.0, cov_min - 1.2), 100.6)

        handles, labels = ax_mae.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.96),
            ncol=2,
            framealpha=0.92,
        )
        fig.suptitle(title, y=1.03, fontsize=11, fontweight="bold")

    fig.tight_layout(rect=(0, 0, 1, 0.86) if coverage_col is not None else None)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    if not show:
        plt.close(fig)
    return fig


def generate_all_project_figures(
    data_dir: str | Path = "data",
    results_dir: str | Path = "results",
    figures_dir: str | Path = "figures",
) -> None:
    """Generate all EDA and experiment figures (H1-H5, S1-S4) from saved CSVs."""
    results_path = Path(results_dir)
    figures_path = Path(figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)

    extracted_dir = download_and_extract_movielens_100k(data_dir)
    raw_ratings_df, _ = load_movielens_ratings_and_movies(extracted_dir)
    ratings_df, _, _ = clean_and_audit_ratings_dataframe(raw_ratings_df)
    plot_movielens_eda(ratings_df, save_path=figures_path / "fig0_eda.png")

    h1_df = pd.read_csv(results_path / "H1_user_similarity.csv")
    plot_bar_with_error_bars(
        h1_df,
        x_col="similarity",
        title="H1: User Similarity Metric Comparison (k=30, n/50, dev-from-mean)",
        xlabel="Similarity Function",
        save_path=figures_path / "fig_H1_user_similarity.png",
    )

    h2_df = pd.read_csv(results_path / "H2_significance_weighting.csv", keep_default_na=False)
    plot_bar_with_error_bars(
        h2_df,
        x_col="similarity",
        hue_col="significance_weighting",
        legend_title="Significance Weighting",
        title="H2: Effect of Significance Weighting (None vs n/50)",
        xlabel="Similarity Function",
        save_path=figures_path / "fig_H2_significance_weighting.png",
    )

    h3_bestn_df = pd.read_csv(results_path / "H3_best_n.csv")
    plot_dual_axis_mae_and_coverage(
        h3_bestn_df,
        x_col="parameter",
        title="H3a: Best-n Neighbourhood Size Sweep (MAE & Coverage)",
        xlabel="Neighbourhood Size k",
        save_path=figures_path / "fig_H3a_best_n.png",
    )

    h3_thresh_df = pd.read_csv(results_path / "H3_threshold.csv")
    plot_dual_axis_mae_and_coverage(
        h3_thresh_df,
        x_col="parameter",
        title="H3b: Weight Threshold Sweep (MAE & Coverage)",
        xlabel="Similarity Threshold",
        save_path=figures_path / "fig_H3b_threshold.png",
    )

    h4_df = pd.read_csv(results_path / "H4_normalization.csv")
    plot_bar_with_error_bars(
        h4_df,
        x_col="normalization",
        title="H4: Rating Normalization Comparison (User-Based kNN)",
        xlabel="Normalization Strategy",
        save_path=figures_path / "fig_H4_normalization.png",
    )

    h5_df = pd.read_csv(results_path / "H5_baselines.csv")
    plot_bar_with_error_bars(
        h5_df,
        x_col="baseline",
        title="H5: Non-Personalized Baselines (x = 0.8)",
        xlabel="Baseline Model",
        save_path=figures_path / "fig_H5_baselines.png",
    )

    s1_df = pd.read_csv(results_path / "S1_item_similarity.csv")
    plot_bar_with_error_bars(
        s1_df,
        x_col="similarity",
        title="S1: Item-Item Similarity Comparison (k=30)",
        xlabel="Item Similarity Function",
        save_path=figures_path / "fig_S1_item_similarity.png",
    )

    s2_df = pd.read_csv(results_path / "S2_item_neighbourhood_size.csv")
    plot_dual_axis_mae_and_coverage(
        s2_df,
        x_col="k",
        title="S2: Item Neighbourhood Size Sweep (Adjusted Cosine)",
        xlabel="Item Neighbourhood Size k",
        save_path=figures_path / "fig_S2_item_neighbourhood.png",
    )

    s3_df = pd.read_csv(results_path / "S3_density_sweep.csv")
    plot_multi_line_comparison(
        s3_df,
        x_col="training_share_x",
        series_col="model",
        coverage_col="coverage_mean",
        coverage_err_col="coverage_std",
        title="S3: Item-Based vs User-Based CF Across Training Density x (MAE & Coverage)",
        xlabel="Training Share x",
        save_path=figures_path / "fig_S3_density_sweep.png",
    )

    s4_df = pd.read_csv(results_path / "S4_model_size.csv")
    plot_dual_axis_mae_and_coverage(
        s4_df,
        x_col="model_size_l",
        title="S4: Item Model Size l Sweep (MAE & Coverage)",
        xlabel="Model Size l (Top-l Similar Items Retained per Item)",
        save_path=figures_path / "fig_S4_model_size.png",
    )

    print(f"Generated all 11 figures in {figures_path.resolve()}")


if __name__ == "__main__":
    generate_all_project_figures()
