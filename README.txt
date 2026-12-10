Data Acquisition and Processing — Term Project
Reproducing Herlocker et al. (1999) and Sarwar et al. (2001) on MovieLens-100K

Author(s):
- [Student 1 Name] (Student No: [Student 1 Number])
- [Student 2 Name] (Student No: [Student 2 Number])

Member Contributions (Who Did What):
- [Student 1 Name]: [e.g., Data pipeline, User-based kNN, H1-H5 experiments & report]
- [Student 2 Name]: [e.g., Item-based kNN, S1-S4 experiments, figures & slides]

1. How to Run the Notebook (Recommended / Colab & Local Jupyter)
----------------------------------------------------------------
- Open `notebook.ipynb` in Google Colab or JupyterLab/Jupyter Notebook.
- Run all cells from top to bottom ("Runtime -> Run all").
- The notebook is completely self-contained: it automatically downloads
  `ml-100k.zip` from GroupLens, cleans and splits the data, runs all
  7 pipeline stages and all 9 experiments (H1-H5, S1-S4) across seeds
  1, 2, and 3, and displays all tables and charts.

2. How to Run the Modular Python Package
----------------------------------------
Requirements: Python 3.10+, numpy, pandas, matplotlib, certifi, nbformat, nbconvert, jupyter.

From the project root directory, run:
    python main.py

Or run individual stages:
- `python run_all_experiments.py` : Runs all 9 experiments -> `results/` (CSV tables)
- `python generate_figures.py`    : Generates all 11 charts -> `figures/` (PNG charts)
- `python compile_docs.py`        : Compiles LaTeX documents -> `*.pdf`
- `python build_notebook.py`      : Rebuilds `notebook.ipynb` from the modules

Modular Python files in the project root:
- `data_pipeline.py`       : Acquisition, EDA summary, cleaning, train/test split
- `baselines.py`           : Global Mean, Item Mean, Bias-from-Mean
- `user_knn.py`            : Tunable User-Based kNN (Herlocker et al. 1999)
- `item_knn.py`            : Tunable Item-Based kNN (Sarwar et al. 2001)
- `evaluation.py`          : MAE, RMSE, Coverage & multi-seed harness
- `generate_figures.py`    : Publication-quality plots from `results/`

3. Report and Presentation (LaTeX)
----------------------------------
- `student-info.tex`   -> shared student metadata included by report & slides
- `report.tex`         -> compiles to `report.pdf`
- `slides.tex`         -> compiles to `slides.pdf`

Note: `.pdf` files, `figures/`, `results/`, `notebook.ipynb`, and downloaded `data/` are excluded from Git via `.gitignore`.
