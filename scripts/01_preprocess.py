#!/usr/bin/env python3
"""Step 01: Prepare canonical proteomes, 126-allele panel, 2,693 diploid genotypes, and 12-virus peptide universe."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description="Preprocess Phase 1 & Phase 2 cohorts.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--config-dir", type=Path, default=None)
    p.add_argument("--phase", choices=["all", "1", "2"], default="all")
    args = p.parse_args()

    if args.data_dir is not None:
        os.environ["DATA_DIR"] = str(args.data_dir.resolve())
    if args.results_dir is not None:
        os.environ["RESULTS_DIR"] = str(args.results_dir.resolve())
    if args.config_dir is not None:
        os.environ["CONFIG_DIR"] = str(args.config_dir.resolve())

    if args.phase in ("all", "1"):
        from src import prepare_phase1
        sys.argv = ["prepare_phase1", "--max-genes", "2000"]
        prepare_phase1.main()

    if args.phase in ("all", "2"):
        from src import prepare_phase2
        prepare_phase2.main()


if __name__ == "__main__":
    main()
