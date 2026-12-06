#!/usr/bin/env python3
"""Step 03: Reproduce Figures 1-5, Supplementary Figure S1, and manuscript/supplementary tables (including Table S10 ERAP)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.make_figures_tables import run_figures_and_tables


def main() -> None:
    p = argparse.ArgumentParser(description="Generate manuscript figures and summary tables.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--figures-dir", type=Path, default=None)
    p.add_argument("--tables-dir", type=Path, default=None)
    args = p.parse_args()

    out = run_figures_and_tables(args.data_dir, args.results_dir, args.figures_dir, args.tables_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
