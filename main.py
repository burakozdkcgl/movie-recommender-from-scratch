"""
Master Entry Point (`main.py`) for the Collaborative Filtering Term Project.

Executes the 4 modular stages in order:
1. Run all 9 experiments (H1-H5, S1-S4) across 3 seeds -> `results/*.csv`
2. Generate all EDA & experiment figures from `results/` -> `figures/*.png`
3. Compile LaTeX report -> `report.pdf`
4. Build and execute `notebook.ipynb` with all outputs saved.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from build_notebook import make_notebook
from compile_docs import compile_all_project_documents
from generate_figures import generate_all_project_figures
from run_all_experiments import run_all_project_experiments


def main() -> None:
    print("=" * 70)
    print("STEP 1/4: Running experiments and saving CSV tables...")
    print("=" * 70)
    tables = run_all_project_experiments()
    for exp_id, df in tables.items():
        print(f"\n--- {exp_id} ---")
        print(df.to_string(index=False))

    print("\n" + "=" * 70)
    print("STEP 2/4: Generating figures from saved results...")
    print("=" * 70)
    generate_all_project_figures()

    print("\n" + "=" * 70)
    print("STEP 3/4: Compiling LaTeX report...")
    print("=" * 70)
    if shutil.which("pdflatex") is not None:
        compile_all_project_documents()
    else:
        print("[Warning] `pdflatex` not found on PATH; skipping PDF compilation.")

    print("\n" + "=" * 70)
    print("STEP 4/4: Building and executing notebook.ipynb...")
    print("=" * 70)
    notebook = make_notebook()
    notebook_path = Path("notebook.ipynb")
    with open(notebook_path, "w", encoding="utf-8") as f:
        nbf.write(notebook, f)
    print(f"Wrote {notebook_path} ({len(notebook['cells'])} cells).")

    if importlib.util.find_spec("nbconvert") is not None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "jupyter",
                "nbconvert",
                "--to",
                "notebook",
                "--execute",
                "--inplace",
                "--ExecutePreprocessor.timeout=600",
                str(notebook_path),
            ],
            check=True,
        )
        print("Executed and saved outputs in notebook.ipynb.")
    else:
        print("[Warning] `nbconvert` not found; notebook created without execution.")

    print("\nAll 4 modular steps finished successfully!")


if __name__ == "__main__":
    main()
