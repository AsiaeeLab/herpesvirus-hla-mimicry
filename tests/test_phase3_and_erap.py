"""Unit tests for Phase 3 calibration/convergence & Section S4 ERAP1/ERAP2 stratification."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.erap_stratification import (
    ERAP1_SNPS_10,
    compute_icc_oneway,
    decode_hap_aa,
    greedy_nonoverlapping_subset,
    load_weights,
    partial_corr_ols,
)
from src.run_phase3_audits import split_rhat_and_ess


def test_split_rhat_and_ess_converged_chains():
    rng = np.random.default_rng(123)
    chains = rng.normal(loc=0.0, scale=1.0, size=(4, 400))
    rhat, ess = split_rhat_and_ess(chains)
    assert rhat < 1.02
    assert ess > 600


def test_erap_weights_and_nonoverlapping_subset():
    w = load_weights()
    assert abs(w["erap1"]["L"] - 1.0) < 1e-6
    assert abs(w["erap2"]["R"] - 1.0) < 1e-6
    items = [
        {"peptide": "ABCDEFGHI", "pos": 10, "length": 9},
        {"peptide": "DEFGHIJKL", "pos": 13, "length": 9},  # overlaps pos 10..18
        {"peptide": "STUVWXYZA", "pos": 25, "length": 9},  # disjoint
    ]
    kept = greedy_nonoverlapping_subset(items)
    assert [x["pos"] for x in kept] == [10, 25]


def test_erap1_hap10_and_hap2_decoding():
    # Hap2 backbone: T12, E56, R127, I276, G346, M349, K528, D575, R725, Q730
    row_hap2 = pd.Series({
        "rs72773968": "G|G",
        "rs3734016": "C|C",
        "rs26653": "C|C",
        "rs26618": "T|T",
        "rs27895": "C|C",
        "rs2287987": "T|T",
        "rs30187": "T|T",
        "rs10050860": "C|C",
        "rs17482078": "C|C",
        "rs27044": "G|G",
    })
    lbl, _, _ = decode_hap_aa(row_hap2, 0)
    assert lbl == "Hap2"

    # Hap10: T12, E56, P127, I276, G346, V349, R528, N575, Q725, E730
    row_hap10 = pd.Series({
        "rs72773968": "G|G",
        "rs3734016": "C|C",
        "rs26653": "G|G",
        "rs26618": "T|T",
        "rs27895": "C|C",
        "rs2287987": "C|C",
        "rs30187": "C|C",
        "rs10050860": "T|T",
        "rs17482078": "T|T",
        "rs27044": "C|C",
    })
    assert len(ERAP1_SNPS_10) == 10
    lbl10, _, _ = decode_hap_aa(row_hap10, 0)
    assert lbl10 == "Hap10"


def test_fwl_partial_correlation_removes_population_confounding():
    rng = np.random.default_rng(7)
    n_per_pop = 400
    # Two populations with zero within-pop correlation, but strong global co-variation
    pop = np.repeat(["EUR", "AFR"], n_per_pop)
    x = np.concatenate([rng.binomial(1, 0.50, n_per_pop), rng.binomial(1, 0.15, n_per_pop)]).astype(float)
    y = np.concatenate([rng.binomial(1, 0.45, n_per_pop), rng.binomial(1, 0.10, n_per_pop)]).astype(float)
    r_glob, p_glob, _ = partial_corr_ols(x, y, None)
    assert abs(r_glob) > 0.10 and p_glob < 1e-4
    cov = pd.get_dummies(pd.Series(pop), drop_first=True, dtype=float)
    r_adj, p_adj, _ = partial_corr_ols(x, y, cov)
    assert abs(r_adj) < 0.08 and p_adj > 0.05


def test_icc_oneway_independent_vs_clustered():
    rng = np.random.default_rng(99)
    indep = [rng.normal(0.0, 1.0, size=4) for _ in range(80)]
    assert abs(compute_icc_oneway(indep)) < 0.12
    clust = [rng.normal(loc=i * 0.5, scale=0.1, size=4) for i in range(40)]
    assert compute_icc_oneway(clust) > 0.90


def test_optional_cached_results_integrity():
    res_env = os.environ.get("RESULTS_DIR")
    if not res_env:
        pytest.skip("Set RESULTS_DIR to run integration assertions over precomputed outputs.")
    rdir = Path(res_env)
    p3 = json.loads((rdir / "phase3_audit/phase3_audit_summary.json").read_text())
    cal = p3["exp3a_origin_and_calibration"]["synthetic_calibration"]
    assert abs(cal["independent"]["mean_cond_union_ratio"] - 1.0) < 0.01
    cb = p3["exp3a_origin_and_calibration"]["multichain_curveball_diagnostics"]
    assert cb["netmhcpan"]["split_rhat"] < 1.01
    assert cb["mhcflurry"]["split_rhat"] < 1.01

    ta = json.loads((rdir / "erap_probe/test_a_summary.json").read_text())
    assert ta["phase3_unrelated_2504"]["n_fdr05_adj_pop26"] == 0
    assert ta["nygc3202_overlap_2568"]["n_fdr05_adj_pop26"] == 0
