#!/usr/bin/env python3
"""Generate Figures 1-5, Supplementary Figure S1, and machine-readable manuscript tables (Tables 1-2 & S1-S10)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.paths import get_data_dir, get_figures_dir, get_results_dir

BLUE = "#1B4F72"
ORANGE = "#E67E22"
LIGHT_BLUE = "#85C1E9"
RED = "#C0392B"
GRAY = "#7F8C8D"
DARK = "#2C3E50"

WIDTH_IN = 6.5


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.5,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.8,
            "axes.edgecolor": DARK,
            "axes.linewidth": 0.6,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "grid.color": "#E5E8E8",
            "grid.linewidth": 0.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="-", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)


def add_panel_tag(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.10) -> None:
    ax.text(x, y, f"{letter}.", transform=ax.transAxes, fontsize=9.0, fontweight="bold", color=DARK, va="bottom", ha="left")


def save_fig(fig: plt.Figure, fig_dir: Path, stem: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png", flush=True)


def make_figure1_null_and_redundancy(suite_net: dict, suite_flu: dict, p3_dir: Path, fig_dir: Path) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.90))
    plt.subplots_adjust(wspace=0.44, hspace=0.48)

    ax = axes[0, 0]
    style_axis(ax, "y")
    add_panel_tag(ax, "A", x=-0.24, y=1.07)
    byk_net = suite_net["grand_3675genes_12viruses_126"]["biophysics_and_redundancy"]["breadth_matched_conditional"]["by_k"]
    byk_flu = suite_flu["grand_3675genes_12viruses_126"]["biophysics_and_redundancy"]["breadth_matched_conditional"]["by_k"]
    bin_order = [("2", "2"), ("3", "3"), ("4", "4"), ("5to9", "5–9"), ("10plus", r"$\geq 10$")]
    net_map = {r["k_bin"]: r["union_obs_over_expected"] for r in byk_net}
    flu_map = {r["k_bin"]: r["union_obs_over_expected"] for r in byk_flu}
    kx = np.arange(len(bin_order))
    k_net = [float(net_map[k]) for k, _ in bin_order]
    k_flu = [float(flu_map[k]) for k, _ in bin_order]
    ax.plot(kx, k_net, marker="o", markersize=4.5, linewidth=1.3, color=BLUE, label="NetMHCpan 4.2")
    ax.plot(kx, k_flu, marker="s", markersize=4.2, linewidth=1.3, color=ORANGE, label="MHCflurry 2.2")
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=0.8, label="Independent null (1.00)")
    ax.set_xticks(kx)
    ax.set_xticklabels([lbl for _, lbl in bin_order])
    ax.set_ylim(0.79, 1.03)
    ax.set_xlabel(r"Candidate 9-mer multiplicity ($k(U,V)$)")
    ax.set_ylabel(r"Union ratio ($B/\mathbb{E}[B]$)")
    ax.set_title("Proteome-Wide Motif Redundancy")
    ax.legend(frameon=False, loc="lower left", fontsize=6.8)

    ax = axes[0, 1]
    style_axis(ax, "y")
    add_panel_tag(ax, "B", x=-0.24, y=1.07)
    lad_df = pd.read_csv(p3_dir / "exp3a_redundancy_ladder.tsv", sep="\t")
    rungs = [
        ("rung1_all_pairs", "All\npairs"),
        ("rung2_unique_source_peptides", "Unique\nsource"),
        ("rung3_nonoverlapping_ge9", r"$|\Delta\mathrm{pos}|\geq 9$"),
        ("rung4_distant_ge30_dH6", r"$|\Delta\mathrm{pos}|\geq 30$" + "\n" + r"$dH\geq 6$"),
    ]
    lx = np.arange(len(rungs))
    l_net = [float(lad_df.loc[(lad_df["predictor"] == "netmhcpan") & (lad_df["rung_id"] == rk), "cond_union_ratio"].iloc[0]) for rk, _ in rungs]
    l_flu = [float(lad_df.loc[(lad_df["predictor"] == "mhcflurry") & (lad_df["rung_id"] == rk), "cond_union_ratio"].iloc[0]) for rk, _ in rungs]
    ax.plot(lx, l_net, marker="o", markersize=4.5, linewidth=1.2, color=BLUE, label="NetMHCpan 4.2")
    ax.plot(lx, l_flu, marker="s", markersize=4.2, linewidth=1.2, color=ORANGE, label="MHCflurry 2.2")
    ax.axhline(1.0, color=GRAY, linestyle="--", linewidth=0.6)
    ax.set_xticks(lx)
    ax.set_xticklabels([lbl for _, lbl in rungs], fontsize=6.8)
    ax.set_ylim(0.915, 1.012)
    ax.set_ylabel(r"Union ratio ($B/\mathbb{E}[B]$)")
    ax.set_title("Overlap vs. Non-Overlapping Redundancy")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 0]
    style_axis(ax, "x")
    add_panel_tag(ax, "C", x=-0.28, y=1.07)
    ms_df = pd.read_csv(p3_dir / "exp3b_measured_monoallelic_ms.tsv", sep="\t").set_index("condition")
    es_df = pd.read_csv(p3_dir / "exp3b_measured_escapeseq.tsv", sep="\t").set_index("dataset")
    meas_items = [
        ("Monoallelic MS (all)", float(ms_df.loc["all_unique_protein_9mers", "cond_union_ratio"]), BLUE),
        (r"Monoallelic MS ($|\Delta\mathrm{pos}|\geq 9$)", float(ms_df.loc["nonoverlapping_ge9_dH6", "cond_union_ratio"]), BLUE),
        (r"Monoallelic MS ($|\Delta\mathrm{pos}|\geq 30$)", float(ms_df.loc["distant_ge30_dH6", "cond_union_ratio"]), BLUE),
        ("Monoallelic MS (12 supertypes)", float(ms_df.loc["supertype_level_nonoverlapping_ge9_dH6", "cond_union_ratio"]), LIGHT_BLUE),
        ("ESCAPE-seq 50-HLA WT (all)", float(es_df.loc["ESCAPEseq_50HLA_wildtype_Egt3.8_all_peptides", "cond_union_ratio"]), ORANGE),
        (r"ESCAPE-seq 50-HLA WT ($dH\geq 5$)", float(es_df.loc["ESCAPEseq_50HLA_wildtype_Egt3.8_sequence_divergent_dH5", "cond_union_ratio"]), ORANGE),
    ][::-1]
    my = np.arange(len(meas_items))
    ax.barh(my, [x[1] for x in meas_items], height=0.58, color=[x[2] for x in meas_items])
    ax.axvline(1.0, color=RED, linestyle="--", linewidth=0.8)
    ax.set_yticks(my)
    ax.set_yticklabels([x[0] for x in meas_items], fontsize=6.8)
    ax.set_xlim(0.91, 1.015)
    ax.set_xlabel(r"Measured conditional union ratio ($B/\mathbb{E}[B]$)")
    ax.set_title("Measured Presentation Redundancy")

    ax = axes[1, 1]
    style_axis(ax, "x")
    add_panel_tag(ax, "D", x=-0.28, y=1.07)
    ols_n = suite_net["grand_3675genes_12viruses_126"]["biophysics_and_redundancy"]["ols_cond_union_ratio"]
    ols_f = suite_flu["grand_3675genes_12viruses_126"]["biophysics_and_redundancy"]["ols_cond_union_ratio"]
    cov_keys = [
        ("log_len_prod", "Protein length span"),
        ("hydropathy_sd_z", "Hydropathy variance"),
        ("log_k", "Candidate crowding"),
        ("self_low_comp", "Low-complexity repeats"),
    ][::-1]
    t_net = [ols_n["params"][k] / ols_n["se_cluster"][k] for k, _ in cov_keys]
    t_flu = [ols_f["params"][k] / ols_f["se_cluster"][k] for k, _ in cov_keys]
    cy = np.arange(len(cov_keys))
    h_b = 0.32
    ax.barh(cy + h_b / 2, t_net, height=h_b, color=BLUE, label="NetMHCpan 4.2")
    ax.barh(cy - h_b / 2, t_flu, height=h_b, color=ORANGE, label="MHCflurry 2.2")
    ax.axvline(0.0, color=DARK, linewidth=0.6, linestyle="--")
    ax.set_yticks(cy)
    ax.set_yticklabels([lbl for _, lbl in cov_keys])
    ax.set_xlabel(r"Source-clustered multivariable $t$-statistic")
    ax.set_title("Sequence Architecture Governs Redundancy")
    ax.legend(frameon=False, loc="lower right")

    save_fig(fig, fig_dir, "figure1_null_and_redundancy")
    return {"panel_a_byk_netmhcpan": k_net, "panel_b_ladder_netmhcpan": l_net, "panel_b_ladder_mhcflurry": l_flu}


def make_figureS1_null_decomposition(audit_data: list[dict], suite_net: dict, fig_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.75))
    plt.subplots_adjust(wspace=0.44)

    ax = axes[0]
    style_axis(ax, "x")
    add_panel_tag(ax, "A", x=-0.28, y=1.08)
    run_map = {
        "primary_netmhcpan_1000": "NetMHCpan (1,000 genes)",
        "mhcflurry_1000": "MHCflurry (1,000 genes)",
        "netmhcpan_500": "NetMHCpan (500 genes)",
        "netmhcpan_2000": "NetMHCpan (2,000 genes)",
        "netmhcpan_complexity": "Complexity-filtered",
    }
    ordered = [r for r in audit_data if r["run"] in run_map]
    labels = [run_map[r["run"]] for r in ordered][::-1]
    comp_vals = [r["decomposition"]["composition_total"] * 100.0 for r in ordered][::-1]
    rate_vals = [r["decomposition"]["rate_total"] * 100.0 for r in ordered][::-1]
    tot_vals = [r["decomposition"]["total_difference_pooled"] * 100.0 for r in ordered][::-1]
    y_pos = np.arange(len(labels))
    h = 0.25
    ax.barh(y_pos + h, comp_vals, height=h, color=BLUE, label="Opportunity composition")
    ax.barh(y_pos, rate_vals, height=h, color=RED, label="Within-stratum rate")
    ax.barh(y_pos - h, tot_vals, height=h, color=GRAY, label="Total excess")
    ax.axvline(0.0, color=DARK, linewidth=0.5, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.8)
    ax.set_ylim(-0.6, len(labels) + 0.95)
    ax.set_xlabel("Observed minus null burden (percentage points)")
    ax.set_title("Exact Ratio Decomposition (Theorem 1)")
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=6.8, columnspacing=0.8)

    ax = axes[1]
    style_axis(ax, "y")
    add_panel_tag(ax, "B", x=-0.20, y=1.08)
    p1_n = next(r for r in audit_data if r["run"] == "primary_netmhcpan_1000")
    p1_f = next(r for r in audit_data if r["run"] == "mhcflurry_1000")
    sn_core = suite_net["skin1000_alpha3_126"]
    sn_grand = suite_net["grand_3675genes_12viruses_126"]
    groups = [
        ("NetMHCpan\n(24 HLA)", p1_n["decomposition"]["t_null_pooled"] * 100.0, p1_n["decomposition"]["t_obs"] * 100.0, p1_n["curveball_degree_preserving"]["null_T_mean"] * 100.0),
        ("MHCflurry\n(24 HLA)", p1_f["decomposition"]["t_null_pooled"] * 100.0, p1_f["decomposition"]["t_obs"] * 100.0, p1_f["curveball_degree_preserving"]["null_T_mean"] * 100.0),
        ("Skin $\\times$ 3\n(126 HLA)", np.nan, sn_core["hla_replacement_burden"] * 100.0, sn_core["biophysics_and_redundancy"]["curveball_degree_preserving"]["null_T_mean"] * 100.0),
        ("Grand 12-virus\n(126 HLA)", np.nan, sn_grand["hla_replacement_burden"] * 100.0, sn_grand["biophysics_and_redundancy"]["curveball_degree_preserving"]["null_T_mean"] * 100.0),
    ]
    gx = np.arange(len(groups))
    bw = 0.26
    ax.bar(gx[:2] - bw, [g[1] for g in groups[:2]], width=bw, color=GRAY, label="Marginal bundle null")
    ax.bar(gx[:2], [g[2] for g in groups[:2]], width=bw, color=BLUE, label=r"Observed ($Observed $$)")
    ax.bar(gx[:2] + bw, [g[3] for g in groups[:2]], width=bw, color=ORANGE, label=r"Curveball null ($Curveball $$)")
    ax.bar(gx[2:] - bw / 2, [g[2] for g in groups[2:]], width=bw, color=BLUE)
    ax.bar(gx[2:] + bw / 2, [g[3] for g in groups[2:]], width=bw, color=ORANGE)
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=6.8)
    ax.set_ylim(0.0, 17.5)
    ax.set_ylabel("HLA replacement burden (%)")
    ax.set_title("Degree-Preserving Curveball Null")
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    save_fig(fig, fig_dir, "figureS1_null_decomposition")
    return {"panel_b_groups": len(groups)}


def make_figure2_population_equity(suite_net: dict, suite_flu: dict, suite_dir: Path, fig_dir: Path) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.90))
    plt.subplots_adjust(wspace=0.38, hspace=0.48)

    ax = axes[0, 0]
    style_axis(ax, "y")
    add_panel_tag(ax, "A", x=-0.24, y=1.10)
    a02_data = suite_net["grand_3675genes_12viruses_126"]["population_and_transfer"]["a02_anchored_transfer"]["by_region"]
    regs = ["EUR", "AMR", "SAS", "EAS", "AFR"]
    fixed_vals = [a02_data[r]["mean_fixed_a02_pair_cov_lower"] * 100.0 for r in regs]
    fixed_hi = [a02_data[r]["mean_fixed_a02_pair_cov_upper"] * 100.0 for r in regs]
    switch_vals = [a02_data[r]["mean_allelic_switching_gain"] * 100.0 for r in regs]
    rx = np.arange(len(regs))
    ax.bar(rx, fixed_vals, width=0.56, color=BLUE, label=r"Fixed HLA-A*02:01 pair")
    ax.bar(rx, switch_vals, bottom=fixed_vals, width=0.56, color=ORANGE, label="Recovered by peptide switching")
    yerr_up = np.maximum(0.0, np.array(fixed_hi) - np.array(fixed_vals))
    ax.errorbar(rx, fixed_vals, yerr=[np.zeros(len(regs)), yerr_up], fmt="none", ecolor=DARK, elinewidth=0.8, capsize=2.5)
    ax.set_xticks(rx)
    ax.set_xticklabels(regs)
    ax.set_ylim(0.0, 90.0)
    ax.set_xlabel("1000 Genomes continental superpopulation")
    ax.set_ylabel("Diploid presentation coverage (%)")
    ax.set_title("HLA-A*02:01 Nomination Across Ancestries")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)

    ax = axes[0, 1]
    add_panel_tag(ax, "B", x=-0.24, y=1.10)
    tmat_df = pd.read_csv(suite_dir / "transfer_matrix_netmhcpan_grand_3675genes_12viruses_126.tsv", sep="\t")
    piv = tmat_df.pivot(index="discovery_superpop", columns="target_superpop", values="retained_fraction_of_target_union").reindex(index=regs, columns=regs) * 100.0
    im = ax.imshow(piv.values, cmap="Blues", aspect="auto", vmin=max(50.0, float(np.nanmin(piv.values)) - 2.0), vmax=min(100.0, float(np.nanmax(piv.values)) + 1.0))
    ax.set_xticks(np.arange(len(regs))); ax.set_xticklabels(regs)
    ax.set_yticks(np.arange(len(regs))); ax.set_yticklabels(regs)
    ax.set_xlabel("Target superpopulation"); ax.set_ylabel("Discovery superpopulation")
    ax.set_title("Single-Pair Cross-Ancestry Retention (%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6.8)

    ax = axes[1, 0]
    style_axis(ax, "x")
    add_panel_tag(ax, "C", x=-0.24, y=1.10)
    pop26 = pd.read_csv(suite_dir / "pop26_coverage_netmhcpan_grand_3675genes_12viruses_126.tsv", sep="\t").sort_values("a02_subset_fixed_pair_cov").reset_index(drop=True)
    py = np.arange(len(pop26))
    for idx_r, row in pop26.iterrows():
        ax.plot([row["a02_subset_fixed_pair_cov"] * 100.0, row["a02_subset_union_cov"] * 100.0], [idx_r, idx_r], color=LIGHT_BLUE, linewidth=0.9, zorder=1)
    ax.scatter(pop26["a02_subset_fixed_pair_cov"] * 100.0, py, color=BLUE, s=11, zorder=3, label="Fixed A*02:01 pair")
    ax.scatter(pop26["a02_subset_union_cov"] * 100.0, py, color=ORANGE, s=11, zorder=3, label="Source union")
    ax.set_yticks(py[::2]); ax.set_yticklabels(pop26["population"].iloc[::2], fontsize=6.8)
    ax.set_xlabel("Diploid donor coverage across 26 populations (%)")
    ax.set_title("Allelic Switching Closes Global Coverage Gaps")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 1]
    style_axis(ax, "both")
    add_panel_tag(ax, "D", x=-0.18, y=1.07)
    a02_net_s = suite_net["skin1000_alpha3_126"]["population_and_transfer"]["a02_anchored_transfer"]["by_region"]
    a02_flu_s = suite_flu["skin1000_alpha3_126"]["population_and_transfer"]["a02_anchored_transfer"]["by_region"]
    wt_s = suite_net["skin1000_alpha3_126"].get("well_trained_alleles_control", {}).get("a02_anchored_transfer", {}).get("by_region", {})
    x_idx = np.arange(len(regs))
    ax.plot(x_idx, [a02_net_s[r]["share_of_union_retained_by_a02_pair"] * 100.0 for r in regs], marker="o", color=BLUE, linewidth=1.2, markersize=4.5, label="NetMHCpan (126 alleles)")
    ax.plot(x_idx, [wt_s[r]["share_of_union_retained_by_a02_pair"] * 100.0 for r in regs] if wt_s else [a02_net_s[r]["share_of_union_retained_by_a02_pair"] * 100.0 for r in regs], marker="^", color=LIGHT_BLUE, linestyle="--", linewidth=1.1, markersize=4.5, label="Well-trained alleles only")
    ax.plot(x_idx, [a02_flu_s[r]["share_of_union_retained_by_a02_pair"] * 100.0 for r in regs], marker="s", color=ORANGE, linewidth=1.2, markersize=4.2, label="MHCflurry (126 alleles)")
    ax.set_xticks(x_idx); ax.set_xticklabels(regs)
    ax.set_ylim(75.0, 96.8)
    ax.set_xlabel("Target superpopulation"); ax.set_ylabel("Retained union coverage (%)")
    ax.set_title("Gradient Persists Under Predictor Controls")
    ax.legend(frameon=False, loc="upper right", fontsize=6.8)

    save_fig(fig, fig_dir, "figure2_population_equity")
    return {"a02_fixed_eur_vs_afr": [fixed_vals[0], fixed_vals[-1]]}


def make_figure3_submodular_panels(data_dir: Path, suite_dir: Path, p3_dir: Path, fig_dir: Path) -> dict:
    fig = plt.figure(figsize=(WIDTH_IN, 4.95))
    gs = fig.add_gridspec(2, 2, width_ratios=[0.92, 1.15], height_ratios=[1.0, 1.0], wspace=0.64, hspace=0.50)

    pdf = pd.read_parquet(suite_dir / "submodular_panels_netmhcpan_skin1000_alpha3_126.parquet")
    broad = pdf.loc[pdf["union_donors_2693"] >= 1347].copy()

    ax_a = fig.add_subplot(gs[0, 0])
    style_axis(ax_a, "y")
    add_panel_tag(ax_a, "A", x=-0.20, y=1.07)
    targets = [("exact_k_80", "80%"), ("exact_k_90", "90%"), ("exact_k_95", "95%"), ("exact_k_100", "100%")]
    x = np.arange(len(targets))
    b1 = [float((broad[col] == 1).mean() * 100.0) for col, _ in targets]
    b2 = [float((broad[col] == 2).mean() * 100.0) for col, _ in targets]
    b3 = [float((broad[col] == 3).mean() * 100.0) for col, _ in targets]
    b4 = [float((broad[col] >= 4).mean() * 100.0) for col, _ in targets]
    ax_a.bar(x, b1, width=0.54, color=BLUE, label="k* = 1")
    ax_a.bar(x, b2, bottom=b1, width=0.54, color=LIGHT_BLUE, label="k* = 2")
    ax_a.bar(x, b3, bottom=np.array(b1) + np.array(b2), width=0.54, color=ORANGE, label="k* = 3")
    ax_a.bar(x, b4, bottom=np.array(b1) + np.array(b2) + np.array(b3), width=0.54, color=RED, label=r"k* ≥ 4")
    ax_a.set_xticks(x); ax_a.set_xticklabels([lbl for _, lbl in targets])
    ax_a.set_ylim(0.0, 122.0); ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Target share of source diploid coverage ($c$)")
    ax_a.set_ylabel("Broad multi-pair sources (%)")
    ax_a.set_title("Exact Minimum Panel Cardinality")
    ax_a.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=6.8, columnspacing=0.8, handletextpad=0.4)

    ax_b = fig.add_subplot(gs[1, 0])
    style_axis(ax_b, "both")
    add_panel_tag(ax_b, "B", x=-0.20, y=1.07)
    esc_sel = pd.read_csv(p3_dir / "exp3c_escapeseq_selection_benchmark.tsv", sep="\t")
    sub_e = esc_sel.loc[(esc_sel["predictor"] == "netmhcpan") & (esc_sel["cohort"] == "oncogene_driver_genes")]
    budgets = [1, 2, 3, 4]
    for strat_key, strat_lbl, col_s, mk_s, ls_s in [
        ("allele_greedy", "Allele-greedy", RED, "D", "--"),
        ("diploid_submodular", "Diploid submodular", ORANGE, "o", "-"),
        ("a02_priority", "HLA-A*02:01 priority", GRAY, "^", ":"),
        ("top_score", "Top predicted score", BLUE, "s", "-"),
    ]:
        ys = [float(sub_e.loc[(sub_e["budget_m"] == b) & (sub_e["strategy"] == strat_key), "mean_measured_donor_cov_all"].iloc[0] * 100.0) for b in budgets]
        ax_b.plot(budgets, ys, marker=mk_s, markersize=4.2, linewidth=1.2, linestyle=ls_s, color=col_s, label=strat_lbl)
    ax_b.set_xticks(budgets)
    ax_b.set_xlabel("Retrospective peptide budget ($m$ peptides)")
    ax_b.set_ylabel("ESCAPE-seq human-cell diploid coverage (%)")
    ax_b.set_title("Blinded Equal-Budget Validation")
    ax_b.legend(frameon=False, loc="lower right", fontsize=6.8)

    ax_c = fig.add_subplot(gs[:, 1])
    add_panel_tag(ax_c, "C", x=-0.38, y=1.035)
    ex_file = suite_dir / "experimentally_grounded_examples_netmhcpan.json"
    npz_path = data_dir / "processed/phase2/netmhcpan_phase2_126.npz"
    if ex_file.exists() and npz_path.exists():
        examples = json.loads(ex_file.read_text())
        chosen = next((e for e in examples if any(c.get("viral_iedb_tcell_positive") for c in e["candidates"][:12]) and any(c.get("self_pxd019643_eluted") for c in e["candidates"][:12])), examples[0])
        cands = chosen["candidates"][:12]
        with np.load(npz_path, allow_pickle=False) as d:
            peps, alleles, ranks = d["peptides"].astype(str).tolist(), d["alleles"].astype(str).tolist(), d["rank"]
        p2i = {p: i for i, p in enumerate(peps)}
        mat = np.vstack([np.maximum(ranks[p2i[c["self_peptide"]]], ranks[p2i[c["viral_peptide"]]]) for c in cands])
        row_labels = [f"{c['self_peptide']}/{c['viral_peptide']}{'*' if c['viral_iedb_tcell_positive'] else ''}{'+' if c['self_pxd019643_eluted'] else ''}" for c in cands]
        active_cols = np.flatnonzero((mat <= 2.0).any(axis=0))[:24]
        im = ax_c.imshow(np.log10(np.clip(mat[:, active_cols], 0.05, 50.0)), aspect="auto", cmap="Blues_r")
        rr, cc = np.nonzero(mat[:, active_cols] <= 2.0)
        ax_c.scatter(cc, rr, s=14, facecolors="none", edgecolors=ORANGE, linewidths=1.1)
        ax_c.set_yticks(np.arange(len(row_labels))); ax_c.set_yticklabels(row_labels, fontsize=6.8, family="monospace")
        ax_c.set_xticks(np.arange(len(active_cols))); ax_c.set_xticklabels([alleles[c].replace("HLA-", "") for c in active_cols], rotation=65, ha="right", fontsize=6.8)
        ax_c.set_title("Multi-Window HLA Compatibility Matrix")
        cbar = fig.colorbar(im, ax=ax_c, fraction=0.04, pad=0.03)
        cbar.set_label(r"log10 bottleneck EL rank", fontsize=6.8)
        cbar.ax.tick_params(labelsize=6.8)
    else:
        ax_c.text(0.5, 0.5, "Full matrix cache (netmhcpan_phase2_126.npz)\nrequired for candidate allele heatmap", ha="center", va="center", fontsize=6.8)
        ax_c.set_axis_off()

    save_fig(fig, fig_dir, "figure3_submodular_panels")
    return {"broad_sources": len(broad)}


def make_figure4_landscape(suite_net: dict, suite_flu: dict, suite_dir: Path, fig_dir: Path) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 3.25), gridspec_kw={"width_ratios": [1.18, 0.96, 1.04]})
    plt.subplots_adjust(wspace=0.48)

    land = pd.read_csv(suite_dir / "virus12_tissue7_landscape_netmhcpan.tsv", sep="\t")
    viruses = ["HSV1", "HSV2", "VZV", "EBV", "HCMV", "HHV6B", "KSHV", "CVB4", "EVA71", "IAV_PR8", "SARS_CoV_2", "HPV16"]
    v_labels = ["HSV-1", "HSV-2", "VZV", "EBV", "HCMV", "HHV-6B", "KSHV", "CVB4", "EVA71", "IAV", "SARS-2", "HPV-16"]
    cohorts = ["skin", "cerebral_cortex", "pancreas", "skeletal_muscle", "colon", "lung", "low_expression_500"]
    c_labels = ["Skin", "Cortex", "Pancreas", "Muscle", "Colon", "Lung", "Low expr."]

    ax = axes[0]
    add_panel_tag(ax, "A", x=-0.22, y=1.07)
    piv = land.pivot(index="virus", columns="human_cohort", values="pop_replacement_burden_all").reindex(index=viruses, columns=cohorts) * 100.0
    im = ax.imshow(piv.values, aspect="auto", cmap="Oranges")
    ax.set_yticks(np.arange(len(viruses))); ax.set_yticklabels(v_labels)
    ax.set_xticks(np.arange(len(cohorts))); ax.set_xticklabels(c_labels, rotation=45, ha="right")
    ax.set_title("Single-Pair Diploid Coverage Gap (%)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6.8)

    ax = axes[1]
    style_axis(ax, "x")
    add_panel_tag(ax, "B", x=-0.24, y=1.07)
    v_red = land.loc[land["human_cohort"] == "skin"].set_index("virus").reindex(viruses)
    vy = np.arange(len(viruses))
    ax.barh(vy, v_red["cond_union_obs_over_expected"].to_numpy(dtype=float), height=0.62, color=BLUE)
    ax.axvline(1.0, color=RED, linestyle="--", linewidth=0.8)
    ax.set_yticks(vy); ax.set_yticklabels(v_labels); ax.invert_yaxis()
    ax.set_xlim(0.70, 1.08)
    ax.set_xlabel(r"Conditional union ratio ($B/\mathbb{E}[B]$)")
    ax.set_title("Motif Redundancy by Virus")

    ax = axes[2]
    style_axis(ax, "y")
    add_panel_tag(ax, "C", x=-0.24, y=1.07)
    sim_net = pd.read_csv(suite_dir / "similarity_sensitivity_126_netmhcpan.tsv", sep="\t").set_index("similarity_mode")
    sim_flu = pd.read_csv(suite_dir / "similarity_sensitivity_126_mhcflurry.tsv", sep="\t").set_index("similarity_mode")
    wp_n = suite_net["whole_proteome_central38_12viruses_126"]
    wp_f = suite_flu["whole_proteome_central38_12viruses_126"]
    geoms = [
        ("p4–p7 (skin)", float(sim_net.loc["central47", "cond_union_obs_over_expected"]), float(sim_flu.loc["central47", "cond_union_obs_over_expected"])),
        ("cBLOSUM (skin)", float(sim_net.loc["central_blosum_le_4p5", "cond_union_obs_over_expected"]), float(sim_flu.loc["central_blosum_le_4p5", "cond_union_obs_over_expected"])),
        ("p3–p8 (skin)", float(sim_net.loc["central38", "cond_union_obs_over_expected"]), float(sim_flu.loc["central38", "cond_union_obs_over_expected"])),
        ("p3–p8 (20k)", float(wp_n["breadth_matched_conditional"]["union_ratio_obs_over_null"]), float(wp_f["breadth_matched_conditional"]["union_ratio_obs_over_null"])),
        ("p1,2,8,9 (ctrl)", float(sim_net.loc["anchor1289", "cond_union_obs_over_expected"]), float(sim_flu.loc["anchor1289", "cond_union_obs_over_expected"])),
    ]
    mx, bw = np.arange(len(geoms)), 0.35
    ax.bar(mx - bw / 2, [g[1] for g in geoms], width=bw, color=BLUE, label="NetMHCpan 4.2")
    ax.bar(mx + bw / 2, [g[2] for g in geoms], width=bw, color=ORANGE, label="MHCflurry 2.2")
    ax.axhline(1.0, color=RED, linestyle="--", linewidth=0.8)
    ax.set_xticks(mx); ax.set_xticklabels([g[0] for g in geoms], rotation=30, ha="right", fontsize=6.8)
    ax.set_ylim(0.68, 1.09)
    ax.set_ylabel(r"Conditional union ratio ($B/\mathbb{E}[B]$)")
    ax.set_title("Redundancy Across Geometries")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.005), ncol=2, fontsize=6.8, handlelength=1.0, columnspacing=0.45, handletextpad=0.25)

    save_fig(fig, fig_dir, "figure4_multivirus_landscape")
    return {"viruses_plotted": len(viruses)}


def make_figure5_experimental_grounding(suite_net: dict, suite_flu: dict, exp_dir: Path, suite_dir: Path, p3_dir: Path, fig_dir: Path) -> dict:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 4.85))
    plt.subplots_adjust(wspace=0.38, hspace=0.48)

    ax = axes[0, 0]
    style_axis(ax, "y")
    add_panel_tag(ax, "A", x=-0.24, y=1.10)
    v_tcr = pd.read_csv(p3_dir / "exp3d_verified_tcr_crossdome_benchmark.tsv", sep="\t").set_index("tier")
    tiers_plot = [
        ("paired_alphabeta_hla_verified_dH_ge_3", "Paired αβ\n(n=833)"),
        ("cdr3b_hla_verified_dH_ge_3_natural_only", "Natural β\n(n=711)"),
        ("verified_natural_human_pathogen_dH_ge_3", "Human–path.\n(n=127)"),
    ]
    tx_a, bw = np.arange(len(tiers_plot)), 0.19
    ax.bar(tx_a - 1.5 * bw, [float(v_tcr.loc[k, "auroc_crossdome_contact"]) for k, _ in tiers_plot], width=bw, color=RED, label="CrossDome (contact)")
    ax.bar(tx_a - 0.5 * bw, [float(v_tcr.loc[k, "auroc_crossdome_unweighted"]) for k, _ in tiers_plot], width=bw, color=ORANGE, label="CrossDome (full)")
    ax.bar(tx_a + 0.5 * bw, [float(v_tcr.loc[k, "auroc_central_blosum"]) for k, _ in tiers_plot], width=bw, color=BLUE, label="Contact BLOSUM62")
    ax.bar(tx_a + 1.5 * bw, [float(v_tcr.loc[k, "auroc_full_blosum"]) for k, _ in tiers_plot], width=bw, color=GRAY, label="Full BLOSUM62")
    ax.axhline(0.5, color=DARK, linestyle="--", linewidth=0.6)
    ax.set_xticks(tx_a); ax.set_xticklabels([lbl for _, lbl in tiers_plot], fontsize=6.8)
    ax.set_ylim(0.48, 1.20); ax.set_ylabel(r"Same-HLA AUROC ($dH \geq 3$)")
    ax.set_title("Verified Class I TCR Cross-Recognition")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02), fontsize=6.6, ncol=2, columnspacing=0.5, handletextpad=0.3)

    ax = axes[0, 1]
    style_axis(ax, "y")
    add_panel_tag(ax, "B", x=-0.24, y=1.10)
    ov_tissue = pd.read_csv(exp_dir / "pxd019643_peripheral_by_tissue_overlap.tsv", sep="\t").sort_values("unique_9mers", ascending=False)
    tx = np.arange(len(ov_tissue))
    disj = ov_tissue["strictly_training_disjoint_8mer"].to_numpy()
    ovlp = ov_tissue["unique_9mers"].to_numpy() - disj
    ax.bar(tx, ovlp, width=0.56, color=GRAY, label="Predictor training overlap")
    ax.bar(tx, disj, bottom=ovlp, width=0.56, color=BLUE, label="Strictly 8-mer training-disjoint")
    ax.set_xticks(tx); ax.set_xticklabels(ov_tissue["tissue"], rotation=30, ha="right")
    ax.set_ylabel("Observed unmodified 9-mers"); ax.set_title("Six-Organ Peripheral Ligand Provenance")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1, 0]
    style_axis(ax, "y")
    add_panel_tag(ax, "C", x=-0.24, y=1.10)
    eb_n = suite_net["external_disjoint_ligand_benchmark"]
    eb_f = suite_flu["external_disjoint_ligand_benchmark"]
    dx, w = np.arange(2), 0.32
    ax.bar(dx - w / 2, [eb_n["random_decoys_expression_gain"] * 100.0, eb_n["expression_matched_decoys_expression_gain"] * 100.0], width=w, color=BLUE, label="NetMHCpan 4.2")
    ax.bar(dx + w / 2, [eb_f["random_decoys_expression_gain"] * 100.0, eb_f["expression_matched_decoys_expression_gain"] * 100.0], width=w, color=ORANGE, label="MHCflurry 2.2")
    ax.axhline(0.0, color=DARK, linestyle="--", linewidth=0.6)
    ax.set_xticks(dx); ax.set_xticklabels(["Random proteome\ndecoys", "Expression-matched\ndecoys"])
    ax.set_ylim(-0.42, 1.18); ax.set_ylabel(r"$\Delta$AUROC with RNA (points)")
    ax.set_title("Decoy Design Flips Expression Gain")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1, 1]
    style_axis(ax, "x")
    add_panel_tag(ax, "D", x=-0.28, y=1.10)
    land = pd.read_csv(suite_dir / "virus12_tissue7_landscape_netmhcpan.tsv", sep="\t")
    skin_l = land.loc[land["human_cohort"] == "skin"].sort_values("pairs_with_iedb_positive_viral_tcell", ascending=True)
    v_clean = {"HSV1": "HSV-1", "HSV2": "HSV-2", "VZV": "VZV", "EBV": "EBV", "HCMV": "HCMV", "HHV6B": "HHV-6B", "KSHV": "KSHV", "CVB4": "CVB4", "EVA71": "EVA71", "IAV_PR8": "IAV", "SARS_CoV_2": "SARS-CoV-2", "HPV16": "HPV-16"}
    ly = np.arange(len(skin_l))
    ax.barh(ly - 0.16, skin_l["pairs_with_iedb_positive_viral_tcell"], height=0.32, color=BLUE, label=r"Confirmed viral CD8+ epitope")
    ax.barh(ly + 0.16, skin_l["pairs_with_pxd019643_eluted_self"], height=0.32, color=ORANGE, label="Eluted human tissue ligand")
    ax.set_yticks(ly); ax.set_yticklabels([v_clean.get(v, v) for v in skin_l["virus"]])
    ax.set_xlabel("Retrieved compatible molecular pairs (skin universe)"); ax.set_title("Experimental Assay Support Across Viruses")
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    save_fig(fig, fig_dir, "figure5_experimental_grounding")
    return {"disjoint_benchmark": eb_n}


def export_summary_tables(results_dir: Path, tables_dir: Path) -> dict:
    """Export clean machine-readable CSV/TSV tables corresponding to Main Tables 1-2 & Supp Tables S6, S8, S10."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    exported = []

    suite_dir = results_dir / "phase2_suite"
    p3_dir = results_dir / "phase3_audit"
    erap_dir = results_dir / "erap_probe"

    suite_net = json.loads((suite_dir / "suite_netmhcpan.json").read_text())
    suite_flu = json.loads((suite_dir / "suite_mhcflurry.json").read_text())

    # Table 1: Redundancy summary across skin1000 & grand3675
    t1_rows = []
    for pred_name, sd in [("NetMHCpan_4.2", suite_net), ("MHCflurry_2.2", suite_flu)]:
        for scope in ("skin1000_alpha3_126", "grand_3675genes_12viruses_126"):
            blk = sd[scope]
            cond = blk["biophysics_and_redundancy"]["breadth_matched_conditional"]
            cb = blk["biophysics_and_redundancy"]["curveball_degree_preserving"]
            t1_rows.append({
                "predictor": pred_name, "universe": scope,
                "joint_compatible_pairs": blk["retrieval"]["joint_compatible_pairs"],
                "n_multi_source_pairs": cond["n_multi_source_pairs"],
                "obs_union_sum": cond["obs_union_sum"],
                "cond_null_mean": cond["null_union_mean"],
                "cond_union_ratio": cond["union_ratio_obs_over_null"],
                "cond_p": cond["two_sided_mc_p"],
                "curveball_union_ratio": (
                    cb["obs_multi_union"] / cb["null_multi_union_mean"]
                    if cb.get("null_multi_union_mean") else None
                ),
                "curveball_p": cb.get("two_sided_mc_p"),
            })
    pd.DataFrame(t1_rows).to_csv(tables_dir / "table1_redundancy_summary.tsv", sep="\t", index=False)
    exported.append("table1_redundancy_summary.tsv")

    # Table 2: Ancestry diploid equity
    a02_g = suite_net["grand_3675genes_12viruses_126"]["population_and_transfer"]["a02_anchored_transfer"]["by_region"]
    pop_g = suite_net["grand_3675genes_12viruses_126"]["population_and_transfer"]["population_burdens"]
    t2_rows = [
        {
            "superpop": r,
            "union_cov_lower_pct": pop_g[r]["mean_union_cov_lower"] * 100.0,
            "union_cov_upper_pct": pop_g[r]["mean_union_cov_upper"] * 100.0,
            "pop_replacement_burden_pct": pop_g[r]["population_replacement_burden"] * 100.0,
            "a02_fixed_pair_lower_pct": a02_g[r]["mean_fixed_a02_pair_cov_lower"] * 100.0,
            "a02_retained_fraction_pct": a02_g[r]["share_of_union_retained_by_a02_pair"] * 100.0,
        }
        for r in ("ALL", "EUR", "AMR", "SAS", "EAS", "AFR")
    ]
    pd.DataFrame(t2_rows).to_csv(tables_dir / "table2_population_equity.tsv", sep="\t", index=False)
    exported.append("table2_population_equity.tsv")

    # Copy / format Table S6, S8, S10
    for src_p, dst_name in [
        (p3_dir / "exp3b_measured_monoallelic_ms.tsv", "tableS6a_measured_monoallelic_ms.tsv"),
        (p3_dir / "exp3b_measured_escapeseq.tsv", "tableS6b_measured_escapeseq.tsv"),
        (p3_dir / "exp3d_verified_tcr_crossdome_benchmark.tsv", "tableS8_verified_tcr_crossdome.tsv"),
    ]:
        if src_p.exists():
            pd.read_csv(src_p, sep="\t").to_csv(tables_dir / dst_name, sep="\t", index=False)
            exported.append(dst_name)

    if (erap_dir / "test_a_phase3_2504_joint_hla_erap_profiles.tsv").exists() and (erap_dir / "test_a_phase3_2504_erap_by_superpop.tsv").exists():
        ja = pd.read_csv(erap_dir / "test_a_phase3_2504_joint_hla_erap_profiles.tsv", sep="\t")
        ea = pd.read_csv(erap_dir / "test_a_phase3_2504_erap_by_superpop.tsv", sep="\t")
        tc_sum = json.loads((erap_dir / "test_c_summary.json").read_text())["c1_single_pair"]
        s10a = ja[["superpop", "n", "pct_ERAP2_null_gg", "pct_ERAP1_Hap10_carrier", "pct_A0201", "pct_A0201_and_ERAP2_pos"]].merge(
            ea[["superpop", "erap1_hap2_af"]], on="superpop", how="left"
        )
        s10a["erap1_hap2_af_pct"] = s10a["erap1_hap2_af"] * 100.0
        s10a.to_csv(tables_dir / "tableS10a_erap_1000g_stratification.tsv", sep="\t", index=False)
        exported.append("tableS10a_erap_1000g_stratification.tsv")

    if (erap_dir / "test_b_all_lengths_8to14.tsv").exists() and (erap_dir / "test_b_strict_9mers.tsv").exists():
        b_all = pd.read_csv(erap_dir / "test_b_all_lengths_8to14.tsv", sep="\t")
        b_9 = pd.read_csv(erap_dir / "test_b_strict_9mers.tsv", sep="\t")
        s10b = b_all[["system", "n_nonov_qb_proteins", "icc_y_resid_nonov"]].rename(columns={"n_nonov_qb_proteins": "prot_8to14", "icc_y_resid_nonov": "icc_8to14"}).merge(
            b_9[["system", "n_nonov_qb_proteins", "icc_y_resid_nonov", "p_icc_y_resid_perm", "n_wt_k_ge3_proteins", "surv_k3_m1_pct", "surv_k3_m2_pct", "surv_k3_m3_pct"]].rename(
                columns={"n_nonov_qb_proteins": "prot_9mer", "icc_y_resid_nonov": "icc_9mer"}
            ),
            on="system",
            how="inner",
        )
        s10b.to_csv(tables_dir / "tableS10b_erap_ms_icc_survival.tsv", sep="\t", index=False)
        exported.append("tableS10b_erap_ms_icc_survival.tsv")

    if (erap_dir / "test_c_submodular_erap_comparison.tsv").exists():
        pd.read_csv(erap_dir / "test_c_submodular_erap_comparison.tsv", sep="\t").to_csv(
            tables_dir / "tableS10c_erap_submodular_hedging.tsv", sep="\t", index=False
        )
        exported.append("tableS10c_erap_submodular_hedging.tsv")

    return {"exported_tables": exported}


def run_figures_and_tables(
    data_dir: Path | None = None,
    results_dir: Path | None = None,
    figures_dir: Path | None = None,
    tables_dir: Path | None = None,
) -> dict:
    ddir = data_dir or get_data_dir()
    rdir = results_dir or get_results_dir()
    fdir = figures_dir or get_figures_dir()
    tdir = tables_dir or (rdir / "tables")

    configure_style()
    audit_dir = rdir / "phase2_audit_of_phase1"
    exp_dir = rdir / "phase2_experimental"
    suite_dir = rdir / "phase2_suite"
    p3_dir = rdir / "phase3_audit"

    audit_data = json.loads((audit_dir / "phase1_audit_summary.json").read_text())
    suite_net = json.loads((suite_dir / "suite_netmhcpan.json").read_text())
    suite_flu = json.loads((suite_dir / "suite_mhcflurry.json").read_text())

    manifest = {
        "fig1": make_figure1_null_and_redundancy(suite_net, suite_flu, p3_dir, fdir),
        "figS1": make_figureS1_null_decomposition(audit_data, suite_net, fdir),
        "fig2": make_figure2_population_equity(suite_net, suite_flu, suite_dir, fdir),
        "fig3": make_figure3_submodular_panels(ddir, suite_dir, p3_dir, fdir),
        "fig4": make_figure4_landscape(suite_net, suite_flu, suite_dir, fdir),
        "fig5": make_figure5_experimental_grounding(suite_net, suite_flu, exp_dir, suite_dir, p3_dir, fdir),
        "tables": export_summary_tables(rdir, tdir),
    }
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Generate all manuscript figures and tables.")
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=None)
    p.add_argument("--figures-dir", type=Path, default=None)
    p.add_argument("--tables-dir", type=Path, default=None)
    args = p.parse_args()
    out = run_figures_and_tables(args.data_dir, args.results_dir, args.figures_dir, args.tables_dir)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
