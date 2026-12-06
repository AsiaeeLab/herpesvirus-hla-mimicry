#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

DATA_DIR="${DATA_DIR:-./data}"
RESULTS_DIR="${RESULTS_DIR:-./results}"
FIGURES_DIR="${FIGURES_DIR:-./figures}"

echo "[1/6] Running unit & reproducibility tests..."
PYTHONPATH=. python3 -m pytest -q tests

echo "[2/6] Downloading & verifying public datasets..."
python3 scripts/00_download_data.py --data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --phase all

echo "[3/6] Preprocessing proteomes, genotypes, and 12-virus peptide universe..."
python3 scripts/01_preprocess.py --data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --phase all

echo "[4/6] Running core presentation, peripheral ligand, clinical-family, and ERAP analyses..."
python3 scripts/02_analyze.py --data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --stage all

echo "[5/6] Generating manuscript figures and summary tables..."
python3 scripts/03_make_figures_tables.py --data-dir "$DATA_DIR" --results-dir "$RESULTS_DIR" --figures-dir "$FIGURES_DIR"

echo "[6/6] Rendering sequential 5-report exploratory R Markdown suite..."
make eda
