#!/usr/bin/env python3
"""Audit all Phase 1 (24-allotype) runs with Theorem 1 exact ratio decomposition
and Phase 2 conditional nulls (breadth-matched resampling & Curveball).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.phase2_engine import (
    breadth_matched_conditional_null,
    curveball_bipartite_null,
    exact_ratio_decomposition,
    source_pair_decomposition_general,
)

from src.paths import get_data_dir, get_results_dir
DATA_DIR = get_data_dir()
RESULTS_DIR = get_results_dir()
OUT = RESULTS_DIR / "phase2_audit_of_phase1"


def audit_single_run(run_name: str, run_dir: Path, mapping_df: pd.DataFrame, top_genes: int | None) -> dict:
    src_df = pd.read_parquet(run_dir / "sources_tau2p0.parquet")
    pairs_df = pd.read_parquet(run_dir / "pairs.parquet")
    with np.load(run_dir / "pair_matrices.npz") as pm:
        max_rank = pm["max_rank"]
        pair_compat = np.isfinite(max_rank) & (max_rank <= 2.0)

    null_tsv = run_dir / "null_source_matched.tsv"
    null_df = pd.read_csv(null_tsv, sep="\t")

    # Reconstruct exact denominator B_g and numerator R_g per pair-count bin for observed and null!
    # Notice in null_source_matched.tsv:
    # pair_count_bin_{b}_source_pairs = N_b
    # pair_count_bin_{b}_mean_gap = R_b / N_b  =>  R_b = N_b * mean_gap!
    # pair_count_bin_{b}_replacement_burden = R_b / B_b  =>  B_b = R_b / burden (for b >= 2)!
    # And sum_{b} B_b = source_hla_incidence => B_1 = source_hla_incidence - sum_{b>=2} B_b!
    bins = ["1", "2", "3to4", "5to9", "10plus"]
    bin_ranges = {"1": (1, 1), "2": (2, 2), "3to4": (3, 4), "5to9": (5, 9), "10plus": (10, 10**9)}
    b_obs = np.zeros(len(bins), dtype=np.float64)
    r_obs = np.zeros(len(bins), dtype=np.float64)
    for g, b in enumerate(bins):
        lo, hi = bin_ranges[b]
        sub = src_df.loc[src_df["molecular_pair_count"].between(lo, hi)]
        b_obs[g] = float(sub["source_breadth"].sum())
        r_obs[g] = float(sub["replacement_gap"].sum())

    m_reps = len(null_df)
    b_nul = np.zeros((m_reps, len(bins)), dtype=np.float64)
    r_nul = np.zeros((m_reps, len(bins)), dtype=np.float64)
    for g, b in enumerate(bins):
        if b == "1":
            continue
        n_col = null_df[f"pair_count_bin_{b}_source_pairs"].to_numpy(dtype=np.float64)
        mg_col = null_df[f"pair_count_bin_{b}_mean_gap"].fillna(0.0).to_numpy(dtype=np.float64)
        rb_col = null_df[f"pair_count_bin_{b}_replacement_burden"].to_numpy(dtype=np.float64)
        r_g = n_col * mg_col
        b_g = np.where(rb_col > 0, r_g / rb_col, 0.0)
        r_nul[:, g] = r_g
        b_nul[:, g] = b_g
    b_nul[:, 0] = null_df["source_hla_incidence"].to_numpy(dtype=np.float64) - b_nul[:, 1:].sum(axis=1)
    r_nul[:, 0] = 0.0

    decomp_table, decomp_summary = exact_ratio_decomposition(r_obs, b_obs, r_nul, b_nul, bins)
    decomp_table.to_csv(OUT / f"decomp_{run_name}.tsv", sep="\t", index=False)

    # Now reconstruct exact member_lists for conditional breadth-matched & Curveball tests!
    sub_map = mapping_df.copy()
    if top_genes is not None:
        sub_map = sub_map.loc[(sub_map["species"] != "human") | (sub_map["selection_rank"] <= top_genes)]
    self_peps = sorted(sub_map.loc[sub_map["species"] == "human", "peptide"].unique())
    viral_peps = sorted(sub_map.loc[sub_map["species"] != "human", "peptide"].unique())
    s_to_i = {p: i for i, p in enumerate(self_peps)}
    v_to_i = {p: i for i, p in enumerate(viral_peps)}

    s_sources = [[] for _ in range(len(self_peps))]
    for row in sub_map.loc[sub_map["species"] == "human", ["peptide", "species", "protein_id"]].drop_duplicates().itertuples(index=False):
        s_sources[s_to_i[row.peptide]].append(f"{row.species}:{row.protein_id}")
    v_sources = [[] for _ in range(len(viral_peps))]
    for row in sub_map.loc[sub_map["species"] != "human", ["peptide", "species", "protein_id"]].drop_duplicates().itertuples(index=False):
        v_sources[v_to_i[row.peptide]].append(f"{row.species}:{row.protein_id}")

    p_si = pairs_df["self_peptide"].map(s_to_i).to_numpy(dtype=np.int32)
    p_vi = pairs_df["viral_peptide"].map(v_to_i).to_numpy(dtype=np.int32)
    src_rebuilt, member_lists = source_pair_decomposition_general(p_si, p_vi, pair_compat, s_sources, v_sources)
    assert len(src_rebuilt) == len(src_df)
    assert int(src_rebuilt["source_breadth"].sum()) == int(src_df["source_breadth"].sum())
    assert int(src_rebuilt["replacement_gap"].sum()) == int(src_df["replacement_gap"].sum())

    cond_res = breadth_matched_conditional_null(src_rebuilt, member_lists, pair_compat, replicates=999, seed=20261116)
    cond_clean = {k: v for k, v in cond_res.items() if k not in ("per_source_expected_b", "multi_indices")}
    cb_res = curveball_bipartite_null(src_rebuilt, member_lists, pair_compat, replicates=499, block_by_viral_species=True, seed=20261116)

    return {
        "run": run_name,
        "decomposition": decomp_summary,
        "breadth_matched_conditional": cond_clean,
        "curveball_degree_preserving": cb_res,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mapping_df = pd.read_parquet(DATA_DIR / "processed/peptide_map.parquet")
    runs = [
        ("primary_netmhcpan_1000", RESULTS_DIR / "architecture_primary", 1000),
        ("mhcflurry_1000", RESULTS_DIR / "architecture_mhcflurry", 1000),
        ("netmhcpan_500", RESULTS_DIR / "architecture_500", 500),
        ("netmhcpan_2000", RESULTS_DIR / "architecture_2000", 2000),
        ("netmhcpan_complexity", RESULTS_DIR / "architecture_complexity", 1000),
        ("netmhcpan_central38", RESULTS_DIR / "architecture_central38", 1000),
    ]
    all_summaries = []
    for name, rdir, tg in runs:
        res = audit_single_run(name, rdir, mapping_df, tg)
        all_summaries.append(res)
        d = res["decomposition"]
        c = res["breadth_matched_conditional"]
        cb = res["curveball_degree_preserving"]
        print(
            f"[{name}] T_obs={d['t_obs']*100:.3f}% vs T_null={d['t_null_pooled']*100:.3f}% "
            f"(diff={d['total_difference_pooled']*100:+.3f} pp = comp {d['composition_total']*100:+.3f} pp + rate {d['rate_total']*100:+.3f} pp) | "
            f"Cond union ratio={c.get('union_ratio_obs_over_null', float('nan')):.4f} (p={c.get('two_sided_mc_p', float('nan')):.4f}) | "
            f"Curveball T_null={cb.get('null_T_mean', 0)*100:.3f}% (diff={cb.get('T_obs_minus_null', 0)*100:+.3f} pp, p={cb.get('two_sided_mc_p', 1):.4f})",
            flush=True,
        )

    (OUT / "phase1_audit_summary.json").write_text(json.dumps(all_summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
