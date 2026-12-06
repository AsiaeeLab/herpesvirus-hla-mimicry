#!/usr/bin/env python3
"""Step 02: Run core Phase 1 decomposition, IEDB/PXD019643 grounding, Phase 2 126-allele suite, Phase 3 audits, and Section S4 ERAP stratification."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> None:
    p = argparse.ArgumentParser(description="Run full empirical analysis pipeline.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--config-dir", type=Path, default=None)
    p.add_argument("--scratch-dir", type=Path, default=None)
    p.add_argument("--erap-raw-dir", type=Path, default=None)
    p.add_argument(
        "--stage",
        choices=["all", "predict", "audit", "experimental", "suite", "phase3", "erap"],
        default="all",
    )
    args = p.parse_args()

    if args.data_dir is not None:
        os.environ["DATA_DIR"] = str(args.data_dir.resolve())
    if args.results_dir is not None:
        os.environ["RESULTS_DIR"] = str(args.results_dir.resolve())
    if args.config_dir is not None:
        os.environ["CONFIG_DIR"] = str(args.config_dir.resolve())
    if args.scratch_dir is not None:
        os.environ["SCRATCH_DIR"] = str(args.scratch_dir.resolve())

    if args.stage == "predict":
        from src import run_predictions
        sys.argv = ["run_predictions", "--predictor", "both"]
        run_predictions.main()
        return

    if args.stage in ("all", "audit"):
        from src import audit_phase1_nulls
        audit_phase1_nulls.main()

    if args.stage in ("all", "experimental"):
        from src import analyze_iedb_and_ligands
        analyze_iedb_and_ligands.main()

    if args.stage in ("all", "suite"):
        from src import run_phase2_suite
        sys.argv = ["run_phase2_suite"]
        run_phase2_suite.main()

    if args.stage in ("all", "phase3"):
        from src import run_phase3_audits
        run_phase3_audits.main()

    if args.stage in ("all", "erap"):
        from src import erap_stratification
        erap_stratification.run_erap_pipeline(
            args.data_dir, args.results_dir, args.config_dir, args.erap_raw_dir
        )


if __name__ == "__main__":
    main()
