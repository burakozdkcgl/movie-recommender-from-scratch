"""
Compile LaTeX Report, Presentation, and Speaking Guide to PDF using `pdflatex`.

Runs two passes per `.tex` file so cross-references and page counts
settle cleanly.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Iterable


DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"

DEFAULT_TEX_TARGETS = (
    DOCS_DIR / "report.tex",
    DOCS_DIR / "presentation.tex",
    DOCS_DIR / "presentation_speaking_guide.tex",
    DOCS_DIR / "turkish_study_notes.tex",
)

LATEX_AUX_EXTENSIONS = (
    ".aux",
    ".log",
    ".out",
    ".toc",
    ".nav",
    ".snm",
    ".vrb",
    ".bbl",
    ".blg",
    ".fls",
    ".fdb_latexmk",
    ".synctex.gz",
    ".lof",
    ".lot",
)


def _unlink_with_retry(path: Path, retries: int = 3, delay: float = 0.2) -> bool:
    """Try unlinking `path`, retrying briefly on transient Windows file locks."""
    for attempt in range(retries):
        try:
            path.unlink()
            return True
        except PermissionError as exc:
            if attempt < retries - 1:
                time.sleep(delay)
            else:
                print(f"Warning: skipping locked auxiliary file {path.name}: {exc}")
                return False
        except FileNotFoundError:
            return False
    return False


def clean_latex_aux_files(tex_file: Path) -> int:
    """Remove intermediate LaTeX build files for `tex_file` and return count removed."""
    removed = 0
    for ext in LATEX_AUX_EXTENSIONS:
        aux_path = tex_file.parent / f"{tex_file.stem}{ext}"
        if aux_path.exists() and _unlink_with_retry(aux_path):
            removed += 1
    return removed


def compile_latex_document(
    tex_path: str | Path,
    passes: int = 2,
    clean: bool = True,
) -> Path:
    """
    Compile a single `.tex` file to `.pdf` in its own directory.

    Parameters
    ----------
    tex_path : str or Path
        Path to the `.tex` source file.
    passes : int
        Number of `pdflatex` passes (default 2).
    clean : bool
        If True (default), delete `.aux`, `.log`, and other intermediate LaTeX
        artifacts once the PDF is verified to exist and be non-empty.

    Returns
    -------
    Path
        Path to the generated `.pdf` file.
    """
    if shutil.which("pdflatex") is None:
        raise FileNotFoundError(
            "`pdflatex` was not found on PATH. Install MiKTeX or TeX Live to compile PDFs."
        )

    tex_file = Path(tex_path).resolve()
    if not tex_file.exists():
        raise FileNotFoundError(f"TeX file not found: {tex_file}")

    cmd = ["pdflatex", "-interaction=nonstopmode", tex_file.name]
    for pass_idx in range(1, passes + 1):
        print(f"Compiling {tex_file.name} (pass {pass_idx}/{passes}) ...")
        result = subprocess.run(
            cmd,
            cwd=tex_file.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"pdflatex failed on {tex_file} (exit {result.returncode}):\n"
                + result.stdout[-1500:]
            )

    pdf_path = tex_file.with_suffix(".pdf")
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Expected non-empty PDF was not produced: {pdf_path}")

    print(f"Generated: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    if clean:
        removed = clean_latex_aux_files(tex_file)
        print(f"Cleaned {removed} LaTeX auxiliary file(s) for {tex_file.stem}.")
    return pdf_path


def compile_all_project_documents(
    targets: Iterable[str | Path] = DEFAULT_TEX_TARGETS,
    clean: bool = True,
) -> None:
    """Compile all project LaTeX documents (report, presentation, speaking guide)."""
    for target in targets:
        compile_latex_document(target, clean=clean)


if __name__ == "__main__":
    compile_all_project_documents()
