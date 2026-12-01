SHELL := /bin/bash
PYTHON ?= python3
RSCRIPT ?= Rscript
DATA_DIR ?= ./data
RESULTS_DIR ?= ./results
FIGURES_DIR ?= ./figures

.PHONY: install test download verify-data preprocess analyze figures eda all clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. $(PYTHON) -m pytest -q tests

download:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/00_download_data.py --data-dir $(DATA_DIR) --results-dir $(RESULTS_DIR) --phase all

verify-data:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/00_download_data.py --data-dir $(DATA_DIR) --verify-only

preprocess:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/01_preprocess.py --data-dir $(DATA_DIR) --results-dir $(RESULTS_DIR) --phase all

analyze:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/02_analyze.py --data-dir $(DATA_DIR) --results-dir $(RESULTS_DIR) --stage all

figures:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) scripts/03_make_figures_tables.py --data-dir $(DATA_DIR) --results-dir $(RESULTS_DIR) --figures-dir $(FIGURES_DIR)

eda:
	cd notebooks && $(RSCRIPT) -e "for (f in c('01_data_exploration_and_qc.Rmd','02_structural_geometry_rank_calibration_and_conservation.Rmd','03_thymic_tolerance_and_multi_herpesvirus_convergence.Rmd','04_transethnic_hla_families_and_diploid_cliffs.Rmd','05_erap_independence_submodular_relays_and_validation.Rmd','00_index.Rmd')) rmarkdown::render(f, quiet=TRUE, envir=new.env(parent=globalenv()))"

all: test download preprocess analyze figures eda

clean:
	find . -name "__pycache__" -o -name ".pytest_cache" | xargs -r rm -rf
