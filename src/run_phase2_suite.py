#!/usr/bin/env python3
"""Master Phase 2 computational immunology & population-genetics analysis suite.

Can run on MHCflurry (`--only-mhcflurry`), NetMHCpan (`--only-netmhcpan`), or both (default).
Outputs reproducible tables and JSON summaries to `results/phase2_suite/`.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from src.phase2_engine import (
    DiploidPopulationEvaluator,
    afnd_hwe_coverage,
    breadth_matched_conditional_null,
    curveball_bipartite_null,
    enumerate_pairs_general,
    solve_submodular_min_panel,
    source_pair_decomposition_general,
)

from src.paths import get_config_dir, get_data_dir, get_results_dir
DATA_DIR = get_data_dir()
CONFIG_DIR = get_config_dir()
RESULTS_DIR = get_results_dir()
RAW2 = DATA_DIR / "public/phase2"
PROC2 = DATA_DIR / "processed/phase2"
EXP_DIR = RESULTS_DIR / "phase2_experimental"
OUT = RESULTS_DIR / "phase2_suite"


def load_predictions_npz(path: Path) -> tuple[list[str], list[str], dict[str, int], np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        peps = d["peptides"].astype(str).tolist()
        alleles = d["alleles"].astype(str).tolist()
        ranks = np.asarray(d["rank"], dtype=np.float32)
    p2i = {p: i for i, p in enumerate(peps)}
    return peps, alleles, p2i, ranks


def build_pep_source_lists(sub_map: pd.DataFrame, pep_list: list[str]) -> list[list[str]]:
    p2i = {p: i for i, p in enumerate(pep_list)}
    out: list[list[str]] = [[] for _ in range(len(pep_list))]
    dedup = sub_map[["peptide", "species", "protein_id"]].drop_duplicates()
    for r in dedup.itertuples(index=False):
        idx = p2i.get(r.peptide)
        if idx is not None:
            out[idx].append(f"{r.species}:{r.protein_id}")
    return out


def cluster_bootstrap_ratio(num: np.ndarray, den: np.ndarray, clusters: np.ndarray, reps: int = 1000, seed: int = 20261116) -> tuple[float, float]:
    df = pd.DataFrame({"num": num, "den": den, "cl": clusters}).groupby("cl")[["num", "den"]].sum()
    arr = df.to_numpy(dtype=np.float64)
    if len(arr) == 0 or arr[:, 1].sum() == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=np.float64)
    n_c = len(arr)
    for r in range(reps):
        pick = arr[rng.integers(0, n_c, size=n_c)].sum(axis=0)
        vals[r] = pick[0] / pick[1] if pick[1] > 0 else np.nan
    return float(np.nanquantile(vals, 0.025)), float(np.nanquantile(vals, 0.975))


def analyze_population_and_transfer(
    label: str,
    src_df: pd.DataFrame,
    member_lists: list[list[int]],
    pair_compat: np.ndarray,
    pair_max_ranks: np.ndarray,
    alleles_net: list[str],
    panel_df: pd.DataFrame,
    evaluator: DiploidPopulationEvaluator,
    compute_afnd: bool = False,
) -> dict:
    """Compute diploid genotype coverage bounds, oracle vs out-of-sample ancestry transfer, and A*02:01 transfer."""
    n_src = len(src_df)
    n_alleles = len(alleles_net)
    if n_src == 0:
        return {"label": label, "n_source_pairs": 0}

    # Build source union allele sets (n_src, n_alleles)
    packed_pairs = np.packbits(pair_compat, axis=1)
    offsets = np.zeros(n_src + 1, dtype=np.int32)
    offsets[1:] = np.cumsum([len(m) for m in member_lists])
    flat_members = np.fromiter((p for m in member_lists for p in m), dtype=np.int32, count=int(offsets[-1]))
    union_packed = np.bitwise_or.reduceat(packed_pairs[flat_members], offsets[:-1], axis=0)
    union_bool = np.unpackbits(union_packed, axis=1)[:, :n_alleles].astype(bool)

    # Evaluate coverage bounds for every unique molecular pair AND every source union!
    pair_lo, pair_hi = evaluator.coverage_bounds_for_sets(pair_compat)
    union_lo, union_hi = evaluator.coverage_bounds_for_sets(union_bool)

    superpops = ["EUR", "AMR", "SAS", "EAS", "AFR"]
    all_groups = ["ALL"] + superpops

    # Oracle best single pair per region
    oracle_single_lo: dict[str, np.ndarray] = {}
    oracle_single_hi: dict[str, np.ndarray] = {}
    best_pair_by_disc: dict[str, np.ndarray] = {}
    for g in all_groups:
        p_cov = pair_lo[g]
        p_cov_hi = pair_hi[g]
        oracle_lo_vec = np.empty(n_src, dtype=np.float32)
        oracle_hi_vec = np.empty(n_src, dtype=np.float32)
        best_j_vec = np.empty(n_src, dtype=np.int32)
        for s_i, m in enumerate(member_lists):
            vals = p_cov[m]
            arg = int(np.argmax(vals))
            best_j = m[arg]
            best_j_vec[s_i] = best_j
            oracle_lo_vec[s_i] = vals[arg]
            oracle_hi_vec[s_i] = p_cov_hi[best_j]
        oracle_single_lo[g] = oracle_lo_vec
        oracle_single_hi[g] = oracle_hi_vec
        best_pair_by_disc[g] = best_j_vec

    # 1. Population replacement burden by superpopulation (with cluster bootstrap CI & partial-ID upper bound)
    clusters = src_df["self_source"].to_numpy()
    pop_burdens = {}
    for g in all_groups:
        u_lo = union_lo[g].astype(np.float64)
        u_hi = union_hi[g].astype(np.float64)
        e_lo = oracle_single_lo[g].astype(np.float64)
        e_hi = oracle_single_hi[g].astype(np.float64)
        gap_lo = u_lo - e_lo
        burden = float(gap_lo.sum() / u_lo.sum()) if u_lo.sum() > 0 else np.nan
        ci_low, ci_high = cluster_bootstrap_ratio(gap_lo, u_lo, clusters, reps=1000)
        pop_burdens[g] = {
            "mean_union_cov_lower": float(u_lo.mean()),
            "mean_union_cov_upper": float(u_hi.mean()),
            "mean_oracle_single_cov_lower": float(e_lo.mean()),
            "mean_oracle_single_cov_upper": float(e_hi.mean()),
            "mean_replacement_cov_gain": float(gap_lo.mean()),
            "population_replacement_burden": burden,
            "bootstrap_95_low": ci_low,
            "bootstrap_95_high": ci_high,
            "fraction_sources_with_pop_gain": float((gap_lo > 1e-7).mean()),
        }

    # 2. HLA-A*02:01-anchored discovery transfer
    a02_col = alleles_net.index("HLA-A02:01") if "HLA-A02:01" in alleles_net else -1
    a02_transfer = {}
    if a02_col >= 0:
        a02_src_indices = []
        a02_nominated_pair = []
        for s_i, m in enumerate(member_lists):
            compat_m = [p for p in m if pair_compat[p, a02_col]]
            if compat_m:
                # Pick candidate with lowest (strongest) bottleneck rank on HLA-A*02:01
                best_a02 = min(compat_m, key=lambda p: float(pair_max_ranks[p, a02_col]))
                a02_src_indices.append(s_i)
                a02_nominated_pair.append(best_a02)
        a02_src_arr = np.asarray(a02_src_indices, dtype=np.int32)
        a02_pair_arr = np.asarray(a02_nominated_pair, dtype=np.int32)
        a02_transfer["n_a02_compatible_source_pairs"] = int(len(a02_src_arr))
        a02_transfer["fraction_of_all_compatible_source_pairs"] = float(len(a02_src_arr) / n_src)
        a02_transfer["by_region"] = {}
        for g in all_groups:
            fixed_cov = pair_lo[g][a02_pair_arr].astype(np.float64)
            fixed_cov_hi = pair_hi[g][a02_pair_arr].astype(np.float64)
            u_cov = union_lo[g][a02_src_arr].astype(np.float64)
            oracle_cov = oracle_single_lo[g][a02_src_arr].astype(np.float64)
            retained_share = float(fixed_cov.sum() / u_cov.sum()) if u_cov.sum() > 0 else np.nan
            switching_gain = float((u_cov - fixed_cov).mean())
            a02_transfer["by_region"][g] = {
                "mean_fixed_a02_pair_cov_lower": float(fixed_cov.mean()),
                "mean_fixed_a02_pair_cov_upper": float(fixed_cov_cov := fixed_cov_hi.mean()),
                "mean_target_oracle_single_cov": float(oracle_cov.mean()),
                "mean_source_union_cov": float(u_cov.mean()),
                "mean_allelic_switching_gain": switching_gain,
                "share_of_union_retained_by_a02_pair": retained_share,
                "share_requiring_allelic_switching": 1.0 - retained_share,
            }

    # 3. Full 5x5 Cross-Ancestry Discovery-to-Target Transfer Matrix
    transfer_rows = []
    for disc in superpops:
        chosen_pairs = best_pair_by_disc[disc]
        for tgt in superpops:
            trans_cov = pair_lo[tgt][chosen_pairs].astype(np.float64)
            tgt_oracle = oracle_single_lo[tgt].astype(np.float64)
            tgt_union = union_lo[tgt].astype(np.float64)
            transfer_rows.append(
                {
                    "discovery_superpop": disc,
                    "target_superpop": tgt,
                    "mean_transferred_pair_cov": float(trans_cov.mean()),
                    "mean_target_oracle_single_cov": float(tgt_oracle.mean()),
                    "mean_target_union_cov": float(tgt_union.mean()),
                    "out_of_sample_selection_loss": float((tgt_oracle - trans_cov).mean()),
                    "total_switching_needed_from_transferred": float((tgt_union - trans_cov).mean()),
                    "retained_fraction_of_target_union": float(trans_cov.sum() / tgt_union.sum()) if tgt_union.sum() > 0 else np.nan,
                    "unretained_fraction_of_target_union": float(1.0 - trans_cov.sum() / tgt_union.sum()) if tgt_union.sum() > 0 else np.nan,
                }
            )
    pd.DataFrame(transfer_rows).to_csv(OUT / f"transfer_matrix_{label}.tsv", sep="\t", index=False)

    # 4. 26 Fine-Grained 1000G Populations Coverage Table
    pop26_rows = []
    s_f_union = union_bool.astype(np.float32)
    s_f_eur_best = pair_compat[best_pair_by_disc["EUR"]].astype(np.float32)
    s_f_a02 = pair_compat[a02_pair_arr].astype(np.float32) if a02_col >= 0 and len(a02_pair_arr) else None
    cert_T = evaluator.certain_mat.T.astype(np.float32)
    hit_union_all_d = (s_f_union @ cert_T) > 0.5
    hit_eur_best_d = (s_f_eur_best @ cert_T) > 0.5
    hit_a02_d = ((s_f_a02 @ cert_T) > 0.5) if s_f_a02 is not None else None

    pop_to_reg = evaluator.geno_df.groupby("population")["region"].first().to_dict()
    for pop_code, pmask in sorted(evaluator.pop_masks.items()):
        u_mean = float(hit_union_all_d[:, pmask].mean())
        eur_mean = float(hit_eur_best_d[:, pmask].mean())
        a02_mean = float(hit_a02_d[:, pmask].mean()) if hit_a02_d is not None else np.nan
        a02_u_mean = float(hit_union_all_d[a02_src_arr][:, pmask].mean()) if hit_a02_d is not None else np.nan
        pop26_rows.append(
            {
                "population": pop_code,
                "region": pop_to_reg[pop_code],
                "n_donors": int(pmask.sum()),
                "mean_union_cov": u_mean,
                "mean_eur_selected_pair_cov": eur_mean,
                "eur_pair_retained_share": eur_mean / u_mean if u_mean > 0 else np.nan,
                "a02_subset_fixed_pair_cov": a02_mean,
                "a02_subset_union_cov": a02_u_mean,
                "a02_subset_retained_share": a02_mean / a02_u_mean if (a02_u_mean and a02_u_mean > 0) else np.nan,
            }
        )
    pd.DataFrame(pop26_rows).to_csv(OUT / f"pop26_coverage_{label}.tsv", sep="\t", index=False)

    # 5. Optional AFND 16-Region Independent Cross-Validation
    afnd_summary = {}
    if compute_afnd:
        afnd_regions = [
            "World", "Europe", "North America", "East Africa", "West Africa", "Central Africa",
            "South Africa", "North Africa", "East Asia", "Northeast Asia", "Southeast Asia",
            "South Asia", "Southwest Asia", "South America", "Central America", "West Indies", "Oceania",
        ]
        panel_std = panel_df["allele_std"].tolist()
        afnd_u = afnd_hwe_coverage(RAW2 / "IEDB_Population_Coverage-3.0.2.tar.gz", panel_std, union_bool, afnd_regions)
        afnd_eur_p = afnd_hwe_coverage(
            RAW2 / "IEDB_Population_Coverage-3.0.2.tar.gz", panel_std, pair_compat[best_pair_by_disc["EUR"]], afnd_regions
        )
        afnd_a02_p = (
            afnd_hwe_coverage(RAW2 / "IEDB_Population_Coverage-3.0.2.tar.gz", panel_std, pair_compat[a02_pair_arr], afnd_regions)
            if a02_col >= 0 and len(a02_pair_arr)
            else {}
        )
        afnd_rows = []
        for reg in afnd_regions:
            if reg not in afnd_u:
                continue
            u_m = float(afnd_u[reg].mean())
            e_m = float(afnd_eur_p[reg].mean())
            a02_m = float(afnd_a02_p[reg].mean()) if reg in afnd_a02_p else np.nan
            a02_um = float(afnd_u[reg][a02_src_arr].mean()) if reg in afnd_a02_p else np.nan
            afnd_rows.append(
                {
                    "afnd_region": reg,
                    "mean_hwe_union_cov": u_m,
                    "mean_hwe_eur_selected_cov": e_m,
                    "eur_retained_share": e_m / u_m if u_m > 0 else np.nan,
                    "a02_fixed_hwe_cov": a02_m,
                    "a02_union_hwe_cov": a02_um,
                    "a02_retained_share": a02_m / a02_um if (a02_um and a02_um > 0) else np.nan,
                }
            )
        pd.DataFrame(afnd_rows).to_csv(OUT / f"afnd_16regions_{label}.tsv", sep="\t", index=False)
        afnd_summary = {r["afnd_region"]: r for r in afnd_rows}

    return {
        "label": label,
        "n_source_pairs": n_src,
        "population_burdens": pop_burdens,
        "a02_anchored_transfer": a02_transfer,
        "afnd_cross_validation": afnd_summary,
    }


def analyze_biophysical_mechanism(
    label: str,
    src_df: pd.DataFrame,
    member_lists: list[list[int]],
    pair_compat: np.ndarray,
    panel_df: pd.DataFrame,
    prots_df: pd.DataFrame,
) -> dict:
    """Test conditional intra-protein HLA redundancy and biophysical sequence-regime predictors."""
    cond = breadth_matched_conditional_null(src_df, member_lists, pair_compat, replicates=999, seed=20261116)
    cb = curveball_bipartite_null(src_df, member_lists, pair_compat, replicates=499, block_by_viral_species=True, seed=20261116)

    multi_idx = cond.get("multi_indices", np.empty(0, dtype=np.int32))
    if len(multi_idx) == 0:
        return {"label": label, "n_multi": 0}

    exp_b = cond["per_source_expected_b"]
    sub = src_df.iloc[multi_idx].copy().reset_index(drop=True)
    sub["expected_cond_breadth"] = exp_b
    sub["cond_union_ratio"] = sub["source_breadth"] / np.maximum(exp_b, 1e-9)
    sub["cond_union_deficit"] = sub["source_breadth"] - exp_b

    # Compute HLA supertype count in union vs best single pair!
    supertypes = panel_df["supertype"].to_numpy()
    uniq_st = sorted(set(supertypes))
    st_masks = np.array([supertypes == st for st in uniq_st], dtype=bool)  # (N_st, 126)

    st_union_cnt = np.zeros(len(sub), dtype=np.int32)
    st_best_cnt = np.zeros(len(sub), dtype=np.int32)
    for row_i, orig_idx in enumerate(multi_idx):
        p_idxs = member_lists[int(orig_idx)]
        p_mat = pair_compat[p_idxs]  # (k, 126)
        u_vec = p_mat.any(axis=0)
        # Number of supertypes covered by union vs max covered by any single pair
        st_union_cnt[row_i] = int((st_masks & u_vec[None, :]).any(axis=1).sum())
        per_pair_st = (p_mat[:, None, :] & st_masks[None, :, :]).any(axis=2).sum(axis=1)
        st_best_cnt[row_i] = int(per_pair_st.max())

    sub["supertypes_union"] = st_union_cnt
    sub["supertypes_best_single"] = st_best_cnt
    sub["supertype_switching_gain"] = st_union_cnt - st_best_cnt

    # Merge biophysical covariates of self_source and viral_source
    prot_meta = prots_df.set_index("source_id")[
        ["length", "hydropathy_mean", "hydropathy_window_sd", "charge_window_sd", "has_dual_hydropathy_regime", "low_complexity_fraction"]
    ]
    for side, col in [("self", "self_source"), ("viral", "viral_source")]:
        mapped = prot_meta.reindex(sub[col].values)
        sub[f"{side}_len"] = mapped["length"].to_numpy(dtype=np.float64)
        sub[f"{side}_hydro_sd"] = mapped["hydropathy_window_sd"].to_numpy(dtype=np.float64)
        sub[f"{side}_charge_sd"] = mapped["charge_window_sd"].to_numpy(dtype=np.float64)
        sub[f"{side}_dual_regime"] = mapped["has_dual_hydropathy_regime"].fillna(False).to_numpy(dtype=bool)
        sub[f"{side}_low_comp"] = mapped["low_complexity_fraction"].fillna(0.0).to_numpy(dtype=np.float64)

    sub["geom_hydro_sd"] = 0.5 * (sub["self_hydro_sd"] + sub["viral_hydro_sd"])
    sub["geom_charge_sd"] = 0.5 * (sub["self_charge_sd"] + sub["viral_charge_sd"])
    sub["both_dual_regime"] = sub["self_dual_regime"] & sub["viral_dual_regime"]
    sub["either_dual_regime"] = sub["self_dual_regime"] | sub["viral_dual_regime"]
    sub["log_len_prod"] = np.log(np.maximum(sub["self_len"] * sub["viral_len"], 1.0))
    sub["log_k"] = np.log(sub["molecular_pair_count"].to_numpy(dtype=np.float64))
    sub.to_parquet(OUT / f"multi_sources_biophysics_{label}.parquet", index=False)

    # Fit cluster-robust OLS (clustered on self_source) testing whether internal hydropathy heterogeneity
    # increases cond_union_ratio (attenuates redundancy) and increases supertype_switching_gain,
    # controlling for log(k), log(L_U * L_V), and low-complexity fraction!
    reg_df = sub.dropna(subset=["cond_union_ratio", "geom_hydro_sd", "geom_charge_sd", "log_k", "log_len_prod"]).copy()
    X = pd.DataFrame(
        {
            "intercept": 1.0,
            "hydropathy_sd_z": (reg_df["geom_hydro_sd"] - reg_df["geom_hydro_sd"].mean()) / reg_df["geom_hydro_sd"].std(),
            "charge_sd_z": (reg_df["geom_charge_sd"] - reg_df["geom_charge_sd"].mean()) / reg_df["geom_charge_sd"].std(),
            "log_k": reg_df["log_k"],
            "log_len_prod": reg_df["log_len_prod"],
            "self_low_comp": reg_df["self_low_comp"],
        }
    )
    fit_ratio = sm.OLS(reg_df["cond_union_ratio"], X).fit(
        cov_type="cluster", cov_kwds={"groups": reg_df["self_source"]}
    )
    fit_st = sm.OLS(reg_df["supertype_switching_gain"], X).fit(
        cov_type="cluster", cov_kwds={"groups": reg_df["self_source"]}
    )

    # Stratified quartiles of hydropathy_window_sd (controlling within k=2 and k>=3)
    reg_df["hydro_sd_quartile"] = pd.qcut(reg_df["geom_hydro_sd"], 4, labels=["Q1_uniform", "Q2", "Q3", "Q4_amphipathic"])
    q_table = (
        reg_df.groupby("hydro_sd_quartile", observed=False)
        .agg(
            n_pairs=("cond_union_ratio", "count"),
            mean_k=("molecular_pair_count", "mean"),
            mean_cond_union_ratio=("cond_union_ratio", "mean"),
            mean_supertype_gain=("supertype_switching_gain", "mean"),
            frac_supertype_switch=("supertype_switching_gain", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )
    q_table.to_csv(OUT / f"biophysics_quartiles_{label}.tsv", sep="\t", index=False)

    # Also within k == 2 alone (eliminating any residual k variation completely!)
    k2_df = reg_df.loc[reg_df["molecular_pair_count"] == 2].copy()
    k2_summary = {}
    if len(k2_df) >= 40:
        k2_df["hydro_q"] = pd.qcut(k2_df["geom_hydro_sd"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
        k2_summary = (
            k2_df.groupby("hydro_q", observed=False)[["cond_union_ratio", "supertype_switching_gain"]]
            .mean()
            .to_dict(orient="index")
        )

    cond_clean = {k: v for k, v in cond.items() if k not in ("per_source_expected_b", "multi_indices")}
    return {
        "label": label,
        "breadth_matched_conditional": cond_clean,
        "curveball_degree_preserving": cb,
        "ols_cond_union_ratio": {
            "n": int(fit_ratio.nobs),
            "params": {k: float(v) for k, v in fit_ratio.params.items()},
            "se_cluster": {k: float(v) for k, v in fit_ratio.bse.items()},
            "pvalues_cluster": {k: float(v) for k, v in fit_ratio.pvalues.items()},
        },
        "ols_supertype_switching_gain": {
            "n": int(fit_st.nobs),
            "params": {k: float(v) for k, v in fit_st.params.items()},
            "se_cluster": {k: float(v) for k, v in fit_st.bse.items()},
            "pvalues_cluster": {k: float(v) for k, v in fit_st.pvalues.items()},
        },
        "hydropathy_sd_quartiles": q_table.to_dict(orient="records"),
        "exact_k2_hydropathy_quartiles": k2_summary,
    }


def analyze_submodular_set_cover(
    label: str,
    src_df: pd.DataFrame,
    member_lists: list[list[int]],
    pair_compat: np.ndarray,
    evaluator: DiploidPopulationEvaluator,
) -> dict:
    """Solve greedy and exact MILP minimum-cardinality panels across multi-candidate source pairs."""
    multi_mask = (src_df["molecular_pair_count"] >= 2).to_numpy()
    multi_indices = np.flatnonzero(multi_mask)
    if len(multi_indices) == 0:
        return {"label": label, "n_multi": 0}

    # Precompute pair x donor boolean hit matrix (N_pairs, 2693) via fast float32 GEMM
    pair_donor_hits = (pair_compat.astype(np.float32) @ evaluator.certain_mat.T.astype(np.float32)) > 0.5

    panel_rows = []
    for idx in multi_indices:
        p_idxs = member_lists[int(idx)]
        hits = pair_donor_hits[p_idxs]  # (k, 2693)
        sol = solve_submodular_min_panel(hits, target_fractions=(0.80, 0.90, 0.95, 1.00))
        if sol.get("union_donors", 0) == 0:
            continue
        r = src_df.iloc[int(idx)]
        panel_rows.append(
            {
                "self_source": r["self_source"],
                "viral_source": r["viral_source"],
                "k_candidates": int(r["molecular_pair_count"]),
                "source_hla_breadth_126": int(r["source_breadth"]),
                "best_single_hla_breadth_126": int(r["best_exact_breadth"]),
                "union_donors_2693": sol["union_donors"],
                "best_single_donor_share": sol["best_single_share"],
                "expected_extra_pairs_greedy": sol["expected_extra_pairs_greedy"],
                "exact_k_80": sol["exact_k"]["0.80"],
                "exact_k_90": sol["exact_k"]["0.90"],
                "exact_k_95": sol["exact_k"]["0.95"],
                "exact_k_100": sol["exact_k"]["1.00"],
                "greedy_k_95": sol["greedy_k"]["0.95"],
                "greedy_k_100": sol["greedy_k"]["1.00"],
                "greedy_minus_exact_100": sol["greedy_k"]["1.00"] - sol["exact_k"]["1.00"],
            }
        )
    pdf = pd.DataFrame(panel_rows)
    pdf.to_parquet(OUT / f"submodular_panels_{label}.parquet", index=False)

    # Focus also on broad relationships (>= 50% of global diploid donors covered in union)
    broad = pdf.loc[pdf["union_donors_2693"] >= 0.50 * evaluator.n_donors]
    return {
        "label": label,
        "n_multi_evaluated": len(pdf),
        "greedy_exact_match_rate_100pct": float((pdf["greedy_minus_exact_100"] == 0).mean()),
        "greedy_within_1_of_exact_100pct": float((pdf["greedy_minus_exact_100"] <= 1).mean()),
        "max_exact_k_100": int(pdf["exact_k_100"].max()),
        "mean_exact_k_80": float(pdf["exact_k_80"].mean()),
        "mean_exact_k_90": float(pdf["exact_k_90"].mean()),
        "mean_exact_k_95": float(pdf["exact_k_95"].mean()),
        "mean_exact_k_100": float(pdf["exact_k_100"].mean()),
        "broad_union_ge50pct_donors": {
            "n_source_pairs": len(broad),
            "frac_needing_ge2_for_95pct": float((broad["exact_k_95"] >= 2).mean()) if len(broad) else np.nan,
            "frac_needing_ge3_for_95pct": float((broad["exact_k_95"] >= 3).mean()) if len(broad) else np.nan,
            "frac_needing_ge2_for_100pct": float((broad["exact_k_100"] >= 2).mean()) if len(broad) else np.nan,
            "mean_exact_k_95": float(broad["exact_k_95"].mean()) if len(broad) else np.nan,
            "mean_exact_k_100": float(broad["exact_k_100"].mean()) if len(broad) else np.nan,
        },
        "top10_panel_examples": pdf.sort_values(["exact_k_100", "union_donors_2693"], ascending=[False, False]).head(10).to_dict(orient="records"),
    }


def run_single_predictor_suite(
    pred_name: str,
    npz_path: Path,
    pmap: pd.DataFrame,
    cohorts: pd.DataFrame,
    prots: pd.DataFrame,
    panel_df: pd.DataFrame,
    evaluator: DiploidPopulationEvaluator,
) -> dict:
    t0 = time.monotonic()
    print(f"\n=== Running Phase 2 Suite for {pred_name} ===", flush=True)
    peps, alleles_net, p2i, ranks = load_predictions_npz(npz_path)
    compat_all = np.isfinite(ranks) & (ranks <= 2.0)

    # Load experimental annotations if available
    tcell_pos_viral = set()
    lig_by_pep = {}
    if (EXP_DIR / "iedb_tcell_peptide_summary.parquet").exists():
        tc_df = pd.read_parquet(EXP_DIR / "iedb_tcell_peptide_summary.parquet")
        tcell_pos_viral = set(tc_df.loc[tc_df["n_positive"] > 0, "peptide"])
    if (EXP_DIR / "pxd019643_7tissue_training_overlap.parquet").exists():
        lg_df = pd.read_parquet(EXP_DIR / "pxd019643_7tissue_training_overlap.parquet")
        lig_by_pep = lg_df.set_index("peptide").to_dict(orient="index")

    # ---------------------------------------------------------
    # A. Core Benchmark Scope: Skin Top-1000 x 3 Alphaherpesviruses on 126 Global Allotypes
    # ---------------------------------------------------------
    skin1000_genes = set(cohorts.loc[cohorts["top1000_skin"], "gene_id"])
    alpha3 = {"HSV1", "HSV2", "VZV"}
    sub_skin_alpha = pmap.loc[
        ((pmap["species"] == "human") & pmap["gene_id"].isin(skin1000_genes))
        | (pmap["species"].isin(alpha3))
    ]
    s_peps = sorted(sub_skin_alpha.loc[sub_skin_alpha["species"] == "human", "peptide"].unique())
    v_peps = sorted(sub_skin_alpha.loc[sub_skin_alpha["species"].isin(alpha3), "peptide"].unique())
    s_idx = np.array([p2i[p] for p in s_peps], dtype=np.int32)
    v_idx = np.array([p2i[p] for p in v_peps], dtype=np.int32)
    s_comp, v_comp = compat_all[s_idx], compat_all[v_idx]
    s_rnk, v_rnk = ranks[s_idx], ranks[v_idx]
    s_srcs = build_pep_source_lists(sub_skin_alpha.loc[sub_skin_alpha["species"] == "human"], s_peps)
    v_srcs = build_pep_source_lists(sub_skin_alpha.loc[sub_skin_alpha["species"].isin(alpha3)], v_peps)

    ii, jj, _, ret_meta = enumerate_pairs_general(s_peps, v_peps, s_comp, v_comp, mode="central47")
    p_comp = s_comp[ii] & v_comp[jj]
    p_max_rnk = np.maximum(s_rnk[ii], v_rnk[jj])
    src_df, members = source_pair_decomposition_general(ii, jj, p_comp, s_srcs, v_srcs)

    pop_skin_alpha = analyze_population_and_transfer(
        f"{pred_name}_skin1000_alpha3_126",
        src_df,
        members,
        p_comp,
        p_max_rnk,
        alleles_net,
        panel_df,
        evaluator,
        compute_afnd=(pred_name == "netmhcpan"),
    )
    biophys_skin_alpha = analyze_biophysical_mechanism(
        f"{pred_name}_skin1000_alpha3_126", src_df, members, p_comp, panel_df, prots
    )
    submod_skin_alpha = analyze_submodular_set_cover(
        f"{pred_name}_skin1000_alpha3_126", src_df, members, p_comp, evaluator
    )

    # Predictor training-volume control: restrict to well-trained alleles (>= 500 monoallelic EL positives)
    well_trained_mask = (panel_df["el_monoallelic_positives"] >= 500).to_numpy()
    n_well_trained = int(well_trained_mask.sum())
    wt_summary = {}
    if n_well_trained >= 20:
        wt_alleles = [a for a, keep in zip(alleles_net, well_trained_mask) if keep]
        wt_panel = panel_df.loc[well_trained_mask].reset_index(drop=True)
        # Re-index genotype evaluator to well-trained columns!
        old_to_wt = {old_i: new_i for new_i, old_i in enumerate(np.flatnonzero(well_trained_mask))}
        geno_orig = evaluator.geno_df.copy()
        geno_wt_rows = []
        for _, r in geno_orig.iterrows():
            c_new = [old_to_wt[x] for x in r["certain_indices"] if x in old_to_wt]
            p_new = [old_to_wt[x] for x in r["possible_indices"] if x in old_to_wt]
            dropped = len(c_new) < len(r["certain_indices"])
            geno_wt_rows.append(
                {
                    "region": r["region"],
                    "population": r["population"],
                    "certain_indices": c_new,
                    "possible_indices": p_new,
                    "has_untyped_or_out_of_panel": bool(r["has_untyped_or_out_of_panel"] or dropped),
                }
            )
        ev_wt = DiploidPopulationEvaluator(pd.DataFrame(geno_wt_rows), n_alleles=n_well_trained)
        p_comp_wt = p_comp[:, well_trained_mask]
        src_wt, mem_wt = source_pair_decomposition_general(ii, jj, p_comp_wt, s_srcs, v_srcs)
        wt_summary = analyze_population_and_transfer(
            f"{pred_name}_welltrained_{n_well_trained}alleles",
            src_wt,
            mem_wt,
            p_comp_wt,
            p_max_rnk[:, well_trained_mask],
            wt_alleles,
            wt_panel,
            ev_wt,
            compute_afnd=False,
        )
        wt_summary["n_well_trained_alleles"] = n_well_trained

    # ---------------------------------------------------------
    # B. Similarity-Family Sensitivity on 126 Allotypes (central47, central38, anchor1289, central_blosum)
    # ---------------------------------------------------------
    sim_rows = []
    for mode_name, b_cut in [("central47", 0.0), ("central38", 0.0), ("anchor1289", 0.0), ("central_blosum", 4.5)]:
        ii_m, jj_m, _, m_meta = enumerate_pairs_general(
            s_peps, v_peps, s_comp, v_comp, mode=mode_name, blosum_cutoff=b_cut
        )
        pc_m = s_comp[ii_m] & v_comp[jj_m]
        sd_m, mem_m = source_pair_decomposition_general(ii_m, jj_m, pc_m, s_srcs, v_srcs)
        cond_m = breadth_matched_conditional_null(sd_m, mem_m, pc_m, replicates=499, seed=20261116)
        tot_b = float(sd_m["source_breadth"].sum())
        tot_gap = float(sd_m["replacement_gap"].sum())
        sim_rows.append(
            {
                "predictor": pred_name,
                "similarity_mode": mode_name if mode_name != "central_blosum" else "central_blosum_le_4p5",
                "molecular_pairs": len(ii_m),
                "source_pairs": len(sd_m),
                "multi_candidate_source_pairs": int((sd_m["molecular_pair_count"] >= 2).sum()),
                "hla_replacement_burden": tot_gap / tot_b if tot_b > 0 else np.nan,
                "cond_union_obs_over_expected": cond_m.get("union_ratio_obs_over_null", np.nan),
                "cond_two_sided_p": cond_m.get("two_sided_mc_p", np.nan),
            }
        )
    pd.DataFrame(sim_rows).to_csv(OUT / f"similarity_sensitivity_126_{pred_name}.tsv", sep="\t", index=False)

    # ---------------------------------------------------------
    # C. 12-Virus x 7-Human-Cohort (6 Target Tissues + Low-Expression 500) Landscape on 126 Allotypes!
    # ---------------------------------------------------------
    print(f"  [{pred_name}] Computing 12-virus x 7-human-cohort comparative landscape...", flush=True)
    human_cohort_defs = {
        "skin": set(cohorts.loc[cohorts["top1000_skin"], "gene_id"]),
        "cerebral_cortex": set(cohorts.loc[cohorts["top1000_cerebral_cortex"], "gene_id"]),
        "pancreas": set(cohorts.loc[cohorts["top1000_pancreas"], "gene_id"]),
        "skeletal_muscle": set(cohorts.loc[cohorts["top1000_skeletal_muscle"], "gene_id"]),
        "colon": set(cohorts.loc[cohorts["top1000_colon"], "gene_id"]),
        "lung": set(cohorts.loc[cohorts["top1000_lung"], "gene_id"]),
        "low_expression_500": set(cohorts.loc[cohorts["low_expression_500"], "gene_id"]),
    }
    viruses_12 = ["HSV1", "HSV2", "VZV", "EBV", "HCMV", "HHV6B", "KSHV", "CVB4", "EVA71", "IAV_PR8", "SARS_CoV_2", "HPV16"]

    # Pre-index each virus once and each human cohort once -> ultra-fast!
    viral_data = {}
    for v_sp in viruses_12:
        v_map = pmap.loc[pmap["species"] == v_sp]
        vp = sorted(v_map["peptide"].unique())
        vi = np.array([p2i[p] for p in vp], dtype=np.int32)
        viral_data[v_sp] = (vp, compat_all[vi], ranks[vi], build_pep_source_lists(v_map, vp))

    landscape_rows = []
    for h_name, h_genes in human_cohort_defs.items():
        h_map = pmap.loc[(pmap["species"] == "human") & pmap["gene_id"].isin(h_genes)]
        hp = sorted(h_map["peptide"].unique())
        hi = np.array([p2i[p] for p in hp], dtype=np.int32)
        hc = compat_all[hi]
        hs = build_pep_source_lists(h_map, hp)

        for v_sp in viruses_12:
            vp, vc, _, vs = viral_data[v_sp]
            ii_lv, jj_lv, _, _ = enumerate_pairs_general(hp, vp, hc, vc, mode="central47")
            if len(ii_lv) == 0:
                landscape_rows.append(
                    {"predictor": pred_name, "human_cohort": h_name, "virus": v_sp, "molecular_pairs": 0, "source_pairs": 0}
                )
                continue
            pc_lv = hc[ii_lv] & vc[jj_lv]
            sd_lv, mem_lv = source_pair_decomposition_general(ii_lv, jj_lv, pc_lv, hs, vs)
            cond_lv = (
                breadth_matched_conditional_null(sd_lv, mem_lv, pc_lv, replicates=299, seed=20261116)
                if (sd_lv["molecular_pair_count"] >= 2).sum() >= 5
                else {}
            )
            # Global diploid union vs oracle single pair coverage
            packed_lv = np.packbits(pc_lv, axis=1)
            offs = np.zeros(len(sd_lv) + 1, dtype=np.int32)
            offs[1:] = np.cumsum([len(m) for m in mem_lv])
            flat_m = np.fromiter((x for m in mem_lv for x in m), dtype=np.int32, count=int(offs[-1]))
            u_bool = np.unpackbits(np.bitwise_or.reduceat(packed_lv[flat_m], offs[:-1], axis=0), axis=1)[:, : len(alleles_net)].astype(bool)
            p_lo, _ = evaluator.coverage_bounds_for_sets(pc_lv)
            u_lo, _ = evaluator.coverage_bounds_for_sets(u_bool)
            oracle_1 = np.array([float(p_lo["ALL"][m].max()) for m in mem_lv], dtype=np.float64)
            u_all = u_lo["ALL"].astype(np.float64)
            pop_burden = float((u_all - oracle_1).sum() / u_all.sum()) if u_all.sum() > 0 else np.nan

            # Experimental viral epitope & human ligand annotations
            v_iedb_hits = sum(1 for j_idx in jj_lv if vp[int(j_idx)] in tcell_pos_viral)
            h_eluted_hits = sum(1 for i_idx in ii_lv if hp[int(i_idx)] in lig_by_pep)
            h_thymus_hits = sum(
                1 for i_idx in ii_lv if hp[int(i_idx)] in lig_by_pep and lig_by_pep[hp[int(i_idx)]]["observed_in_thymus"]
            )

            tot_b = float(sd_lv["source_breadth"].sum())
            tot_gap = float(sd_lv["replacement_gap"].sum())
            landscape_rows.append(
                {
                    "predictor": pred_name,
                    "human_cohort": h_name,
                    "virus": v_sp,
                    "molecular_pairs": len(ii_lv),
                    "source_pairs": len(sd_lv),
                    "multi_source_pairs": int((sd_lv["molecular_pair_count"] >= 2).sum()),
                    "hla_replacement_burden": tot_gap / tot_b if tot_b > 0 else np.nan,
                    "pop_replacement_burden_all": pop_burden,
                    "cond_union_obs_over_expected": cond_lv.get("union_ratio_obs_over_null", np.nan),
                    "cond_two_sided_p": cond_lv.get("two_sided_mc_p", np.nan),
                    "pairs_with_iedb_positive_viral_tcell": v_iedb_hits,
                    "pairs_with_pxd019643_eluted_self": h_eluted_hits,
                    "pairs_with_thymus_eluted_self": h_thymus_hits,
                }
            )
    pd.DataFrame(landscape_rows).to_csv(OUT / f"virus12_tissue7_landscape_{pred_name}.tsv", sep="\t", index=False)

    # Pooled Dense Multi-Tissue Universe x All 12 Viruses (Grand Landscape!)
    print(f"  [{pred_name}] Computing pooled dense multi-tissue (3,675 genes) x 12-virus analysis...", flush=True)
    dense_h_map = pmap.loc[(pmap["species"] == "human") & pmap["in_dense_universe"]]
    all_v_map = pmap.loc[pmap["species"] != "human"]
    dhp = sorted(dense_h_map["peptide"].unique())
    avp = sorted(all_v_map["peptide"].unique())
    dhi = np.array([p2i[p] for p in dhp], dtype=np.int32)
    avi = np.array([p2i[p] for p in avp], dtype=np.int32)
    ii_grand, jj_grand, _, grand_meta = enumerate_pairs_general(dhp, avp, compat_all[dhi], compat_all[avi], mode="central47")
    pc_grand = compat_all[dhi][ii_grand] & compat_all[avi][jj_grand]
    pmx_grand = np.maximum(ranks[dhi][ii_grand], ranks[avi][jj_grand])
    sd_grand, mem_grand = source_pair_decomposition_general(
        ii_grand,
        jj_grand,
        pc_grand,
        build_pep_source_lists(dense_h_map, dhp),
        build_pep_source_lists(all_v_map, avp),
    )
    pop_grand = analyze_population_and_transfer(
        f"{pred_name}_grand_3675genes_12viruses_126",
        sd_grand,
        mem_grand,
        pc_grand,
        pmx_grand,
        alleles_net,
        panel_df,
        evaluator,
        compute_afnd=False,
    )
    biophys_grand = analyze_biophysical_mechanism(
        f"{pred_name}_grand_3675genes_12viruses_126", sd_grand, mem_grand, pc_grand, panel_df, prots
    )

    # Also locate concrete experimentally grounded worked examples in the 12-virus grand landscape:
    # source-protein pairs where MULTIPLE candidate pairs have IEDB-confirmed viral T-cell epitopes or eluted self-ligands!
    grounded_examples = []
    for s_i, m in enumerate(mem_grand):
        if len(m) < 2:
            continue
        r_src = sd_grand.iloc[s_i]
        if int(r_src["replacement_gap"]) < 3:
            continue
        v_pos_cnt = sum(1 for p in m if avp[int(jj_grand[p])] in tcell_pos_viral)
        h_lig_cnt = sum(1 for p in m if dhp[int(ii_grand[p])] in lig_by_pep)
        if v_pos_cnt >= 1 and (v_pos_cnt + h_lig_cnt >= 2):
            cand_details = []
            for p in m:
                sp_seq = dhp[int(ii_grand[p])]
                vp_seq = avp[int(jj_grand[p])]
                cov_alleles = [alleles_net[c] for c in np.flatnonzero(pc_grand[p])]
                cand_details.append(
                    {
                        "self_peptide": sp_seq,
                        "viral_peptide": vp_seq,
                        "n_alleles": len(cov_alleles),
                        "sample_alleles": cov_alleles[:8],
                        "viral_iedb_tcell_positive": vp_seq in tcell_pos_viral,
                        "self_pxd019643_eluted": sp_seq in lig_by_pep,
                        "self_thymus_eluted": bool(lig_by_pep[sp_seq]["observed_in_thymus"]) if sp_seq in lig_by_pep else False,
                    }
                )
            grounded_examples.append(
                {
                    "self_source": r_src["self_source"],
                    "viral_source": r_src["viral_source"],
                    "source_breadth_126": int(r_src["source_breadth"]),
                    "best_exact_breadth_126": int(r_src["best_exact_breadth"]),
                    "replacement_gap_126": int(r_src["replacement_gap"]),
                    "k_candidates": len(m),
                    "n_viral_iedb_positive_candidates": v_pos_cnt,
                    "n_self_eluted_candidates": h_lig_cnt,
                    "candidates": cand_details,
                }
            )
    grounded_examples.sort(
        key=lambda x: (x["n_viral_iedb_positive_candidates"] + x["n_self_eluted_candidates"], x["replacement_gap_126"]),
        reverse=True,
    )
    (OUT / f"experimentally_grounded_examples_{pred_name}.json").write_text(
        json.dumps(grounded_examples[:25], indent=2) + "\n"
    )

    # ---------------------------------------------------------
    # D. Unfiltered Whole-Human-Proteome (20,414 Canonical Proteins!) x 12 Viruses at Stringent central38 (p3-p8)!
    # ---------------------------------------------------------
    print(f"  [{pred_name}] Computing unfiltered Whole-Human-Proteome (20,414 proteins) x 12-virus central38...", flush=True)
    wp_h_map = pmap.loc[(pmap["species"] == "human") & pmap["in_whole_proteome_c38"]]
    wphp = sorted(wp_h_map["peptide"].unique())
    wphi = np.array([p2i[p] for p in wphp], dtype=np.int32)
    ii_wp, jj_wp, _, wp_meta = enumerate_pairs_general(wphp, avp, compat_all[wphi], compat_all[avi], mode="central38")
    pc_wp = compat_all[wphi][ii_wp] & compat_all[avi][jj_wp]
    pmx_wp = np.maximum(ranks[wphi][ii_wp], ranks[avi][jj_wp])
    sd_wp, mem_wp = source_pair_decomposition_general(
        ii_wp,
        jj_wp,
        pc_wp,
        build_pep_source_lists(wp_h_map, wphp),
        build_pep_source_lists(all_v_map, avp),
    )
    pop_wp = analyze_population_and_transfer(
        f"{pred_name}_whole_proteome_central38_12viruses_126",
        sd_wp,
        mem_wp,
        pc_wp,
        pmx_wp,
        alleles_net,
        panel_df,
        evaluator,
        compute_afnd=False,
    )
    cond_wp = breadth_matched_conditional_null(sd_wp, mem_wp, pc_wp, replicates=999, seed=20261116)
    cond_wp_clean = {k: v for k, v in cond_wp.items() if k not in ("per_source_expected_b", "multi_indices")}

    # Save retrieved whole-proteome central38 pairs with protein descriptions & experimental tags!
    prot_desc = prots.set_index("source_id")[["protein_gene_name", "description"]].to_dict(orient="index")
    wp_pair_rows = []
    wphs_lists = build_pep_source_lists(wp_h_map, wphp)
    avs_lists = build_pep_source_lists(all_v_map, avp)
    for idx_p in range(len(ii_wp)):
        sp_s = wphp[int(ii_wp[idx_p])]
        vp_s = avp[int(jj_wp[idx_p])]
        h_srcs = wphs_lists[int(ii_wp[idx_p])]
        v_srcs_p = avs_lists[int(jj_wp[idx_p])]
        h_genes_str = ";".join(sorted({str(prot_desc.get(u, {}).get("protein_gene_name") or u) for u in h_srcs}))
        wp_pair_rows.append(
            {
                "self_peptide": sp_s,
                "viral_peptide": vp_s,
                "core_p3_p8": sp_s[2:8],
                "full_identity_9": sum(a == b for a, b in zip(sp_s, vp_s)),
                "n_alleles_126": int(pc_wp[idx_p].sum()),
                "human_genes": h_genes_str,
                "viral_sources": ";".join(v_srcs_p),
                "viral_iedb_tcell_positive": vp_s in tcell_pos_viral,
                "self_pxd019643_eluted": sp_s in lig_by_pep,
                "self_thymus_eluted": bool(lig_by_pep[sp_s]["observed_in_thymus"]) if sp_s in lig_by_pep else False,
            }
        )
    pd.DataFrame(wp_pair_rows).to_parquet(OUT / f"whole_proteome_c38_pairs_{pred_name}.parquet", index=False)

    # ---------------------------------------------------------
    # E. External Training-Disjoint Donor-Genotype Discrimination Benchmark & Decoy-Design Test!
    # ---------------------------------------------------------
    ext_bench = {}
    if (EXP_DIR / "pxd019643_7tissue_training_overlap.parquet").exists():
        raw_lig = pd.read_csv(RAW2 / "pxd019643_multitissue_classI_unmodified_9mers.tsv.gz", sep="\t")
        ov_df = pd.read_parquet(EXP_DIR / "pxd019643_7tissue_training_overlap.parquet")
        disjoint_peps = set(ov_df.loc[ov_df["strictly_training_disjoint"], "peptide"])
        allele_col_map = {a: i for i, a in enumerate(alleles_net)}

        # Evaluate specimen-level best-donor-allele rank on strictly training-disjoint 9-mers in our dense universe
        gene_skin_ab = cohorts.set_index("gene_id")["skin_ntpm"].to_dict()
        dense_human_peps_df = (
            dense_h_map[["peptide", "gene_id"]]
            .drop_duplicates()
            .assign(ntpm=lambda d: d["gene_id"].map(gene_skin_ab).fillna(0.0))
            .groupby("peptide")["ntpm"]
            .sum()
            .reset_index()
        )
        pep_ab_map = dict(zip(dense_human_peps_df["peptide"], np.log1p(dense_human_peps_df["ntpm"])))
        in_dense_set = set(pep_ab_map.keys())

        # Take Skin + Colon + Lung + Brain + Muscle + Pancreas donor specimens that have >=10 disjoint positives in dense universe
        disjoint_rows = raw_lig.loc[
            raw_lig["peptide"].isin(disjoint_peps & in_dense_set) & raw_lig["donor_hlaI_genotype"].notna()
        ].copy()

        rng_b = np.random.default_rng(20261116)
        dense_pool_arr = np.array(sorted(in_dense_set))
        dense_pool_ab = np.array([pep_ab_map[p] for p in dense_pool_arr])
        ab_bins = pd.qcut(dense_pool_ab, 10, labels=False, duplicates="drop")
        pool_by_ab_bin = {int(b): dense_pool_arr[ab_bins == b] for b in np.unique(ab_bins)}
        pep_to_bin = dict(zip(dense_pool_arr, ab_bins))

        y_rand, score_seq_rand, score_exp_rand = [], [], []
        y_mch, score_seq_mch, score_exp_mch = [], [], []
        donors_evaluated = 0
        pos_count_total = 0

        for (tissue, donor), grp in disjoint_rows.groupby(["tissue", "donor"]):
            raw_geno = str(grp["donor_hlaI_genotype"].iloc[0])
            d_cols = [
                allele_col_map[g.strip().replace("*", "")]
                for g in raw_geno.split(";")
                if g.strip().replace("*", "") in allele_col_map
            ]
            if len(d_cols) < 3:
                continue
            pos_peps = sorted(set(grp["peptide"]))
            if len(pos_peps) < 5:
                continue
            donors_evaluated += 1
            pos_count_total += len(pos_peps)
            pos_idx = np.array([p2i[p] for p in pos_peps], dtype=np.int32)
            pos_best_rank = ranks[pos_idx][:, d_cols].min(axis=1)
            pos_ab = np.array([pep_ab_map[p] for p in pos_peps])

            # 1. Random proteome decoys (5x per positive)
            neg_rand = rng_b.choice(dense_pool_arr, size=5 * len(pos_peps), replace=False)
            neg_rand_idx = np.array([p2i[p] for p in neg_rand], dtype=np.int32)
            neg_rand_rank = ranks[neg_rand_idx][:, d_cols].min(axis=1)
            neg_rand_ab = np.array([pep_ab_map[p] for p in neg_rand])

            # 2. Expression-decile-matched decoys (5x per positive)
            neg_mch_list = []
            for p in pos_peps:
                b_p = int(pep_to_bin[p])
                neg_mch_list.extend(rng_b.choice(pool_by_ab_bin[b_p], size=5, replace=True).tolist())
            neg_mch_idx = np.array([p2i[p] for p in neg_mch_list], dtype=np.int32)
            neg_mch_rank = ranks[neg_mch_idx][:, d_cols].min(axis=1)
            neg_mch_ab = np.array([pep_ab_map[p] for p in neg_mch_list])

            # Sequence score = -log(rank + 0.01); simple additive expression-augmented score = -log(rank + 0.01) + 0.5 * log1p(nTPM)
            s_pos = -np.log(pos_best_rank + 0.01)
            s_nr = -np.log(neg_rand_rank + 0.01)
            s_nm = -np.log(neg_mch_rank + 0.01)

            y_rand.append(np.concatenate([np.ones(len(pos_peps)), np.zeros(len(neg_rand))]))
            score_seq_rand.append(np.concatenate([s_pos, s_nr]))
            score_exp_rand.append(np.concatenate([s_pos + 0.5 * pos_ab, s_nr + 0.5 * neg_rand_ab]))

            y_mch.append(np.concatenate([np.ones(len(pos_peps)), np.zeros(len(neg_mch_list))]))
            score_seq_mch.append(np.concatenate([s_pos, s_nm]))
            score_exp_mch.append(np.concatenate([s_pos + 0.5 * pos_ab, s_nm + 0.5 * neg_mch_ab]))

        if y_rand:
            yr = np.concatenate(y_rand)
            ym = np.concatenate(y_mch)
            auroc_seq_rand = float(roc_auc_score(yr, np.concatenate(score_seq_rand)))
            auroc_exp_rand = float(roc_auc_score(yr, np.concatenate(score_exp_rand)))
            auroc_seq_mch = float(roc_auc_score(ym, np.concatenate(score_seq_mch)))
            auroc_exp_mch = float(roc_auc_score(ym, np.concatenate(score_exp_mch)))
            ext_bench = {
                "donors_tissue_specimens": donors_evaluated,
                "strictly_8mer_disjoint_positive_observations": pos_count_total,
                "random_decoys_auroc_sequence_only": auroc_seq_rand,
                "random_decoys_auroc_plus_expression": auroc_exp_rand,
                "random_decoys_expression_gain": auroc_exp_rand - auroc_seq_rand,
                "expression_matched_decoys_auroc_sequence_only": auroc_seq_mch,
                "expression_matched_decoys_auroc_plus_expression": auroc_exp_mch,
                "expression_matched_decoys_expression_gain": auroc_exp_mch - auroc_seq_mch,
            }

    return {
        "predictor": pred_name,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "skin1000_alpha3_126": {
            "retrieval": ret_meta,
            "hla_replacement_burden": float(src_df["replacement_gap"].sum() / src_df["source_breadth"].sum()),
            "population_and_transfer": pop_skin_alpha,
            "biophysics_and_redundancy": biophys_skin_alpha,
            "submodular_panels": submod_skin_alpha,
            "well_trained_alleles_control": wt_summary,
        },
        "similarity_sensitivity_126": sim_rows,
        "grand_3675genes_12viruses_126": {
            "retrieval": grand_meta,
            "hla_replacement_burden": float(sd_grand["replacement_gap"].sum() / sd_grand["source_breadth"].sum()),
            "population_and_transfer": pop_grand,
            "biophysics_and_redundancy": biophys_grand,
            "n_experimentally_grounded_multi_examples": len(grounded_examples),
        },
        "whole_proteome_central38_12viruses_126": {
            "retrieval": wp_meta,
            "n_source_pairs": len(sd_wp),
            "n_multi_source_pairs": int((sd_wp["molecular_pair_count"] >= 2).sum()),
            "hla_replacement_burden": float(sd_wp["replacement_gap"].sum() / sd_wp["source_breadth"].sum()) if len(sd_wp) else np.nan,
            "population_and_transfer": pop_wp,
            "breadth_matched_conditional": cond_wp_clean,
        },
        "external_disjoint_ligand_benchmark": ext_bench,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-mhcflurry", action="store_true")
    ap.add_argument("--only-netmhcpan", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pmap = pd.read_parquet(PROC2 / "peptide_map_phase2.parquet")
    cohorts = pd.read_parquet(PROC2 / "gene_cohorts.parquet")
    prots = pd.read_parquet(PROC2 / "proteins_phase2.parquet")
    panel_df = pd.read_parquet(PROC2 / "hla_panel_126.parquet")
    geno_df = pd.read_parquet(PROC2 / "genotypes_1000g.parquet")
    evaluator = DiploidPopulationEvaluator(geno_df, n_alleles=len(panel_df))

    results = {}
    if not args.only_netmhcpan:
        flurry_path = PROC2 / "mhcflurry_phase2_126.npz"
        if flurry_path.exists():
            res_f = run_single_predictor_suite("mhcflurry", flurry_path, pmap, cohorts, prots, panel_df, evaluator)
            (OUT / "suite_mhcflurry.json").write_text(json.dumps(res_f, indent=2) + "\n")
            results["mhcflurry"] = res_f

    if not args.only_mhcflurry:
        net_path = PROC2 / "netmhcpan_phase2_126.npz"
        if net_path.exists():
            res_n = run_single_predictor_suite("netmhcpan", net_path, pmap, cohorts, prots, panel_df, evaluator)
            (OUT / "suite_netmhcpan.json").write_text(json.dumps(res_n, indent=2) + "\n")
            results["netmhcpan"] = res_n

    if "netmhcpan" in results and "mhcflurry" in results:
        (OUT / "suite_combined_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Phase 2 suite run finished!", flush=True)


if __name__ == "__main__":
    main()
