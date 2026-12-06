#!/usr/bin/env python3
"""Draw the six publication figures from verified result tables."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from src.paths import get_figures_dir, get_results_dir

RESULTS = get_results_dir()
CHM = RESULTS / "chm_suite"
P3 = RESULTS / "phase3_audit"
P2 = RESULTS / "phase2_suite"
ERAP = RESULTS / "erap_probe"
FIG = get_figures_dir()

INK, SLATE, GRAY, LIGHT = "#0F172A", "#475569", "#64748B", "#CBD5E1"
BLUE, TEAL, EMERALD = "#0072B2", "#0F766E", "#009E73"
ORANGE, ROSE, PLUM, GOLD = "#D55E00", "#9F1239", "#6D28D9", "#D97706"
NAVY = "#1D4E89"
SMALL = 7.2
STRATEGIES = [
    ("allele_greedy", "Allele-greedy", EMERALD, "-", "s"),
    ("diploid_submodular", "Diploid submodular", BLUE, "-", "o"),
    ("a02_priority", "HLA-A*02:01 priority", ORANGE, "--", "^"),
    ("top_score", "Peak-score ranking", GRAY, ":", "D"),
]


def publication_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.2, "text.color": INK,
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "text.latex.preamble": r"\usepackage{helvet}\DeclareMathSizes{7.2}{7.2}{7.1}{7.1}",
        "axes.edgecolor": GRAY, "axes.labelcolor": INK, "axes.labelsize": 8,
        "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .6, "ytick.major.width": .6, "axes.axisbelow": True,
        "legend.fontsize": SMALL, "legend.frameon": False, "legend.borderaxespad": .25,
        "legend.handlelength": 1.45, "legend.handletextpad": .45,
        "legend.columnspacing": .95, "legend.labelspacing": .35,
        "savefig.bbox": None, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def new_figure(width, height):
    publication_style()
    return plt.figure(figsize=(width, height))


def table(path, *, columns=None):
    return pd.read_csv(path, sep="\t", usecols=columns)


def summary():
    return json.loads((CHM / "manuscript_summary.json").read_text())


def organ_atlas():
    atlas = table(CHM / "peripheral_atlas_by_organ.tsv").set_index("organ")
    organs = atlas.drop("All six").sort_values("distinct_ligands", ascending=False).copy()
    organs["share"] = 100 * organs.matched_ligands / organs.distinct_ligands
    return organs, int(atlas.at["All six", "distinct_ligands"])


def driver_benchmark():
    data = table(P3 / "exp3c_escapeseq_selection_benchmark.tsv")
    return data.loc[data.predictor.eq("netmhcpan") & data.cohort.eq("oncogene_driver_genes")]


def assay_hla_count():
    return table(P3 / "exp3b_measured_escapeseq.tsv").n_hla_alleles.unique().item()


def joint_carriage():
    return table(ERAP / "test_a_phase3_2504_joint_hla_erap_profiles.tsv").set_index("superpop")


def panel(fig, left, top, right, bottom, **kwargs):
    """Place axes by their edges in inches, measured from the top left."""
    w, h = fig.get_size_inches()
    return fig.add_axes([left / w, 1 - bottom / h, (right - left) / w,
                         (bottom - top) / h], **kwargs)


def tags(fig, rows, columns=(.09, 3.81)):
    w, h = fig.get_size_inches()
    for top, letters in rows:
        for left, letter in zip(columns, letters):
            fig.text(left / w, 1 - top / h, letter + ".", fontsize=10.9,
                     weight="bold", ha="left", va="top", color=INK)


def key(label, color, marker="o", *, hollow=False):
    return Line2D([], [], ls="none", marker=marker, ms=4.5, mec=color,
                  mfc="white" if hollow else color, label=label)


def note(ax, x, y, label, **kwargs):
    style = dict(size=SMALL, ha="center", va="center")
    ax.text(x, y, label, **(style | kwargs))


def signed(value, precision=2):
    return f"{value:+.{precision}f}".replace("-", "−")


def bracket(ax, x, low, high, cap, color=SLATE):
    ax.vlines(x, low, high, color=color, lw=.9)
    ax.hlines([low, high], x - cap, x + cap, color=color, lw=.9)


def swarm_offsets(ax, values, spacing_pt=2.4):
    """Keep each observed rate at its measured height, packing ties horizontally."""
    scale = ax.figure.dpi / 72
    spacing = spacing_pt * scale
    y = ax.transData.transform(np.column_stack([np.zeros(len(values)), values]))[:, 1]
    offsets = np.zeros(len(values))
    order = np.argsort(y, kind="stable")
    for i, index in enumerate(order):
        previous = order[:i]
        neighbors = previous[y[index] - y[previous] < spacing]
        lanes = np.arange(1, len(neighbors) + 1) * spacing
        candidates = np.r_[0, np.column_stack((-lanes, lanes)).ravel()]
        dx = candidates[:, None] - offsets[neighbors]
        distances = np.hypot(dx, y[index] - y[neighbors])
        available = np.all(distances >= spacing - 1e-8, axis=1)
        offsets[index] = candidates[available][0]
    return offsets * np.diff(ax.get_xlim()).item() / ax.bbox.width


def save_figure(fig, stem, formats=("pdf", "png")):
    """Publish complete files so a reader can render during regeneration."""
    FIG.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=FIG) as staging:
            outputs = [Path(staging) / f"{stem}.{extension}" for extension in formats]
            for path in outputs:
                fig.savefig(path, dpi=300)
            for path in outputs:
                path.replace(FIG / path.name)
    finally:
        plt.close(fig)


def make_fig1():
    fig = new_figure(7.4, 6.4)
    tags(fig, [(.08, "AB"), (3.22, "CD")])
    a = panel(fig, .57, .46, 3.57, 2.62)
    b = panel(fig, 4.26, .46, 7.31, 2.62)
    c = panel(fig, .57, 3.63, 3.57, 5.85)
    d = panel(fig, 4.73, 3.78, 7.29, 5.85)

    pos = table(CHM / "pdb_3d_tcr_hla_contacts_by_position.tsv").set_index("position")
    structures = table(CHM / "pdb_3d_tcr_hla_contacts_per_structure.tsv", columns=[
        "position", "hla_heavy_atom_contacts", "tcr_heavy_atom_contacts"])
    a.axvspan(3.5, 8.5, color="#EAF4FA", zorder=0)
    for partner, offset, color, label in [
        ("hla", -.19, ORANGE, "HLA groove (<4.5 Å)"), ("tcr", .19, BLUE, "TCR αβ (<4.5 Å)")]:
        x = pos.index + offset
        a.bar(x, pos[f"mean_{partner}_contacts"], width=.36, color=color, label=label)
        iqr = structures.groupby("position")[f"{partner}_heavy_atom_contacts"].quantile([.25, .75]).unstack()
        a.vlines(x, iqr[.25], iqr[.75], color=INK, lw=.75)
        a.hlines(iqr[.25], x - .075, x + .075, color=INK, lw=.7)
        a.hlines(iqr[.75], x - .075, x + .075, color=INK, lw=.7)
    core = pos.loc[4:8, "mean_tcr_contacts"].sum() / pos.mean_tcr_contacts.sum()
    note(a, 5.9, 47, f"{core:.1%} of TCR\ncontacts (P4–P8)", color=BLUE, weight="bold")
    for x, y in [(2, 67.5), (9, 77)]:
        note(a, x - .19, y, f"P{x}", color=ORANGE, va="bottom", weight="bold")
    a.set(xticks=pos.index, xticklabels=[f"P{i}" for i in pos.index], ylim=(0, 92),
          xlabel=f"Peptide position ({pos.n_structures.unique().item()} crystal structures)",
          ylabel="Mean heavy-atom contacts")
    a.legend(loc="upper left", ncol=2, borderpad=.1)

    tiers = {"paired_alphabeta_hla_verified_dH_ge_3": "Paired αβ",
             "cdr3b_hla_verified_dH_ge_3_natural_only": "Natural CDR3β",
             "verified_natural_human_pathogen_dH_ge_3": "Pathogen–self"}
    tcr = table(P3 / "exp3d_verified_tcr_crossdome_benchmark.tsv").set_index("tier").loc[list(tiers)]
    methods = [("crossdome_contact", "CrossDome-Contact", BLUE, "o"),
               ("crossdome_unweighted", "CrossDome-Unweighted", TEAL, "D"),
               ("central_blosum", "Contact BLOSUM62", EMERALD, "s"),
               ("full_blosum", "Full 9-mer BLOSUM62", GRAY, "^")]
    x = np.arange(len(tcr))
    for i, (method, label, color, marker) in enumerate(methods):
        centers = x + (i - 1.5) * .18
        values = tcr[f"auroc_{method}"]
        b.scatter(centers, values, s=23, color=color, marker=marker, label=label, zorder=3)
        ci_col = f"study_boot_ci_{method}"
        if ci_col in tcr:
            for center, interval in zip(centers, tcr[ci_col]):
                if pd.notna(interval):
                    bracket(b, center, *json.loads(interval), .045, color)
        if method == "crossdome_contact":
            for center, value in zip(centers, values):
                b.annotate(f"{value:.2f}", (center, value), xytext=(-2, 5),
                           textcoords="offset points", ha="right", color=color,
                           fontsize=SMALL, weight="bold")
    b.axhline(.50, color=GRAY, ls="--", lw=.75)
    b.set(xticks=x, xticklabels=[f"{tiers[k]}\n($n$ = {v})" for k, v in tcr.n_positive_pairs.items()],
          xlim=(-.56, 2.52), ylim=(.48, 1.02), ylabel="Same-HLA discrimination (AUROC)")
    b.legend(loc="lower left", bbox_to_anchor=(0, .065), handlelength=.95, labelspacing=.25)

    eq = table(CHM / "allele_rank_equalization_126.tsv")
    stats = summary()
    loci = ["A", "B", "C"]
    c.set(xlim=(-.56, 2.52), ylim=(0, 21.0))
    ratios = []
    for model, label, offset, color in [("netmhcpan", "NetMHCpan", -.17, BLUE),
                                        ("mhcflurry", "MHCflurry", .17, ORANGE)]:
        values = eq.loc[eq.predictor.eq(model)].groupby("locus").raw_binder_rate_pct
        for i, locus in enumerate(loci):
            v = values.get_group(locus)
            center = i + offset
            c.bar(center, v.mean(), color=color, alpha=.16, width=.27, zorder=0)
            c.scatter(center + swarm_offsets(c, v), v, s=5, color=color,
                      alpha=.65, linewidths=0, label=label if i == 0 else None)
            c.hlines(v.mean(), center - .12, center + .12, lw=2.1, color=color)
        ratios.append(values.mean()["C"] / values.mean()["B"])
    ref = 100 * eq.equalized_binders_top_2pct.unique().item() / stats["module_1b_rank_equalization_netmhcpan"]["n_peptides"]
    c.axhline(ref, ls="--", color=TEAL, lw=1, label=f"{ref:.2f}% equalized ({eq.equalized_binders_top_2pct.unique().item():,} binders)")
    c.annotate(f"HLA-C inflation\n{min(ratios):.2f}×–{max(ratios):.2f}× vs. HLA-B",
               xy=(2.17, values.mean()["C"]), xytext=(1.45, 14.9), fontsize=SMALL, va="center",
               ha="center", color=ROSE, arrowprops=dict(arrowstyle="-|>", lw=.7, color=ROSE))
    counts = eq.groupby("locus").allele_std.nunique()
    c.set(xticks=range(3), xticklabels=[f"HLA-{l}\n($n$ = {counts[l]})" for l in loci],
          ylabel="Called binder fraction (%)")
    c.legend(loc="upper left")

    names = {"VZV": "VZV", "EBV": "EBV", "HSV1": "HSV-1", "KSHV": "KSHV", "HHV6B": "HHV-6B",
             "HCMV": "HCMV", "HSV2": "HSV-2", "HPV16": "HPV-16",
             "SARS_CoV_2": "SARS-CoV-2", "IAV_PR8": "IAV", "HCV_1a": "HCV-1a",
             "HIV_1": "HIV-1", "EVA71": "EVA71", "CVB4": "CVB4"}
    viruses = table(CHM / "viral_conservation_matched_form.tsv").set_index("virus").loc[list(names)]
    colors = viruses.viral_class.map({"Keystone_Herpesvirus": TEAL, "Persistent_Papillomavirus": PLUM,
                                      "Acute_or_Rapidly_Evolving_RNA": ORANGE})
    class_order = ["Keystone_Herpesvirus", "Persistent_Papillomavirus", "Acute_or_Rapidly_Evolving_RNA"]
    viruses = viruses.assign(group=viruses.viral_class.map(class_order.index)).sort_values(
        ["group", "mean_per_res_p47"], ascending=[True, False])
    colors = colors.loc[viruses.index]
    y = np.arange(len(viruses))
    d.scatter(100 * viruses.mean_per_res_p47, y, marker="s", s=47, edgecolors=colors,
              facecolors="white", linewidths=.9, zorder=2)
    d.scatter(100 * viruses.mean_per_res_9mer, y, s=12, color=colors, linewidths=0, zorder=3)
    identity = table(CHM / "conservation_units.tsv").central_mean_pct.item()
    d.axvline(identity, color=GRAY, ls="--", lw=.75)
    for bound in (6.5, 7.5):
        d.axhline(bound, color=LIGHT, lw=.65)
    note(d, 81.9, 1.0, "Keystone herpesviruses", ha="left", color=TEAL, weight="bold")
    note(d, 81.9, 8.5, "Acute & chronic RNA", ha="left", color=ORANGE, weight="bold")
    note(d, 81.9, 7, "Persistent DNA (HPV-16)", color=PLUM, ha="left", weight="bold")
    note(d, 81.9, 3.5, f"P4–P8 mean: {identity:.1f}%", color=SLATE, ha="left")
    d.set(yticks=y, yticklabels=viruses.index.map(names), ylim=(len(y) - .48, -.62), xlim=(81.6, 101.5),
          xlabel="Mean per-residue isolate identity (%)")
    d.legend(handles=[key("9-mer (P1–P9)", SLATE), key("Central (P4–P7)", SLATE, "s", hollow=True)],
             loc="lower right", bbox_to_anchor=(1.02, 1.02), ncol=2)
    save_figure(fig, "fig1_structural_and_keystone_permanence")


def make_fig2():
    fig = new_figure(7.4, 5.4)
    tags(fig, [(.07, "AB"), (2.69, "CD")])
    a = panel(fig, .91, .47, 3.56, 2.11)
    b = panel(fig, 4.28, .47, 7.28, 2.11, sharey=a)
    c = panel(fig, .75, 3.09, 3.55, 4.88)
    d = panel(fig, 4.43, 3.09, 7.28, 4.88)
    atlas, _ = organ_atlas()
    y = np.arange(len(atlas))
    a.barh(y, atlas.distinct_ligands, height=.54, color=SLATE, label="All eluted")
    a.barh(y, atlas.matched_ligands, height=.54, color=BLUE, label="Viral P4–P7 + HLA match")
    b.axvspan(atlas.share.min(), atlas.share.max(), color="#EAF3F8", zorder=0)
    b.hlines(y, 0, atlas.share, color="#89B5CB", lw=1.3)
    b.scatter(atlas.share, y, color=BLUE, s=21, zorder=3)
    for j, row in enumerate(atlas.itertuples()):
        note(a, row.distinct_ligands + 280, j, f"{row.distinct_ligands:,}", ha="left")
        note(b, row.share + .35, j, f"{row.share:.1f}% ({row.matched_ligands:,.0f})",
             ha="left", weight="bold", size=SMALL)
    a.set(yticks=y, yticklabels=[f"{k} ({v})" for k, v in atlas.donors.items()],
          ylim=(len(y) - .48, -.54), xlim=(0, 20400), xticks=[0, 5000, 10000, 15000, 20000],
          xlabel="Distinct MS-eluted nine-mers")
    a.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    a.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, borderpad=0)
    b.tick_params(axis="y", left=False, labelleft=False)
    b.set(xlim=(0, 19.5), xticks=[0, 5, 10, 15],
          xlabel="Herpesvirus-compatible eluted nine-mers (%)")

    dense = table(CHM / "dense_motif_summary.tsv").set_index("min_convergent_herpesviruses")
    c.axhline(1, ls="--", color=GRAY, lw=.8)
    c.plot(dense.index, dense.ind_lineage_enrichment_dense, color=TEAL, lw=1.4)
    c.scatter(dense.index, dense.ind_lineage_enrichment_dense, color=TEAL,
              s=9 * np.log10(dense.obs_human_dense_bulges), zorder=3)
    for k, row in dense.tail(2).iterrows():
        label = f"≥{k} species: {row.ind_lineage_enrichment_dense:.2f}×"
        count = f"{row.obs_human_dense_bulges:,.0f} motifs"
        if k == 5:
            count += f", $z$ = {signed(row.ind_lineage_z_dense, 1)}"
        c.annotate(f"{label}\n({count})", (k, row.ind_lineage_enrichment_dense),
                   xytext=(-7, 2), textcoords="offset points", ha="right", va="bottom",
                   color=TEAL, fontsize=SMALL)
    c.set(xticks=dense.index, xlim=(.72, 6.28), ylim=(.91, 1.42),
          xlabel="Minimum sharing herpesviruses (≥$k$)", ylabel="Observed / independent-lineage\nmotif ratio")

    control = table(P2 / "organ_expression_control.tsv").set_index("predictor")
    for model, color in [("netmhcpan", BLUE), ("mhcflurry", ORANGE)]:
        for design, ls, marker in [("random", "-", "o"), ("expression_matched", "--", "s")]:
            start = control.at[model, f"{design}_decoys_auroc_sequence_only"]
            end = control.at[model, f"{design}_decoys_auroc_plus_expression"]
            # Hollow squares expose the nearly coincident sequence-only estimates.
            d.plot([0, 1], [start, end], ls=ls, marker=marker, color=color, lw=1.25,
                   mfc="none" if ls == "--" else color, ms=5 if ls == "--" else 3)
            note(d, 1.04, end, f"{signed(100 * (end - start))} pp", ha="left", color=color)
    handles = [key("NetMHCpan", BLUE), key("MHCflurry", ORANGE),
               Line2D([], [], color=SLATE, label="Random decoys"),
               Line2D([], [], color=SLATE, ls="--", label="Expression-matched decoys")]
    d.legend(handles=handles, loc="upper left", ncol=2, fontsize=SMALL, borderpad=.05, labelspacing=.22)
    d.set(xticks=[0, 1], xticklabels=["Sequence only", "+ Organ RNA"], xlim=(-.12, 1.47),
          ylim=(.815, .910), ylabel="Pooled ligand discrimination (AUROC)")
    save_figure(fig, "fig2_peripheral_ligand_overlap")


def make_fig3():
    fig = new_figure(7.6, 6.8)
    tags(fig, [(.08, "AB"), (3.86, "CD")])
    a = panel(fig, .62, .43, 3.57, 3.28)
    b = panel(fig, 4.73, .17, 7.49, 3.28)
    c = panel(fig, .65, 4.35, 2.91, 6.22)
    d = panel(fig, 4.92, 4.35, 7.50, 6.22)
    regs = ["EUR", "AMR", "EAS", "AFR", "SAS"]
    region = summary()["module_4_rank_equalized_equity_and_clinical_families"]["rank_equalized_population_equity"]["by_region"]
    region = pd.DataFrame.from_dict(region, orient="index").loc[regs]
    x = np.arange(len(region))
    low, high = region.a02_fixed_cov_lower_pct, region.a02_fixed_cov_upper_pct
    a.bar(x - .18, low, width=.35, color=BLUE, label=r"Single A*02:01 pair ($\underline{\pi}$)")
    a.bar(x + .18, region.a02_source_union_cov_pct, width=.35, color=ORANGE, label="Source-protein union")
    a.errorbar(x - .18, low, yerr=[np.zeros(len(x)), high - low], fmt="none",
               capsize=2, color=INK, lw=.85, label=r"Partial-ID upper bound ($\overline{\pi}$)")
    for j, (value, upper) in enumerate(zip(low, high)):
        note(a, j - .18, upper + 1.1, f"{value:.1f}%", color=SLATE, va="bottom", weight="bold")
    delta = low["SAS"] - low["EUR"]
    a.annotate(f"{signed(delta, 1)} pp cliff\n(EUR vs. SAS)", (3.97, high["SAS"] + 4),
               xytext=(3.22, 70), ha="center", fontsize=SMALL, color=ROSE,
               arrowprops=dict(arrowstyle="-|>", color=ROSE, lw=.75))
    a.set(xticks=x, xticklabels=regs, ylim=(0, 90), ylabel="Diploid donor coverage (%)")
    legend = a.legend(loc="upper left", fontsize=7.2)
    # Draw the lower-bound accent with TeX; the other legend labels use the figure font.
    for label in legend.get_texts():
        if r"\underline" in label.get_text():
            label.set_text(r"\sffamily " + label.get_text())
            label.set_usetex(True)

    pop = table(CHM / "pop26_rank_equalized.tsv").sort_values("a02_fixed_cov_pct")
    y = np.arange(len(pop))
    colors = {"EUR": BLUE, "AMR": PLUM, "EAS": EMERALD, "AFR": GOLD, "SAS": ROSE}
    palette = pop.region.map(colors)
    b.hlines(y, pop.a02_fixed_cov_pct, pop.a02_union_cov_pct, color=palette, lw=1)
    b.scatter(pop.a02_fixed_cov_pct, y, s=12, color=palette, zorder=3)
    b.scatter(pop.a02_union_cov_pct, y, s=13, edgecolors=palette, facecolors="white", zorder=3)
    b.set(yticks=y, yticklabels=pop.population, ylim=(-.8, len(y) - .24),
          xlim=(20, 84), xlabel="Diploid donor coverage (%)")
    b.tick_params(axis="y", labelsize=SMALL, length=1.8, pad=2)
    for i in (0, -1):
        row = pop.iloc[i]
        tick = b.get_yticklabels()[i]
        tick.set_weight("bold")
        tick.set_color(colors[row.region])
    tick_names = pop.population.tolist()
    for i in (0, -1):
        tick_names[i] += f" ({pop.a02_fixed_cov_pct.iloc[i]:.1f}%)"
    b.set_yticks(y, tick_names)
    geo = b.legend(handles=[key(reg, colors[reg], "s") for reg in colors],
                   loc="upper left", handlelength=.8, labelspacing=.22)
    b.add_artist(geo)
    b.legend(handles=[key("Single A*02:01 pair", SLATE), key("Source-protein union", SLATE, hollow=True)],
             loc="lower right")

    matrix = table(CHM / "transfer5x5_rank_equalized.tsv").pivot(
        index="discovery_region", columns="target_region", values="retained_share_of_union_pct").loc[regs, regs]
    im = c.imshow(matrix, cmap="YlGnBu", vmin=91.5, vmax=97.0, aspect="auto")
    for i, j in np.ndindex(matrix.shape):
        value = matrix.iat[i, j]
        note(c, j, i, f"{value:.1f}", size=7.2, weight="bold" if i == j else "normal",
             color="white" if im.norm(value) > .57 else INK)
    c.set(xticks=x, xticklabels=regs, yticks=x, yticklabels=regs,
          xlabel="Target superpopulation", ylabel="Discovery superpopulation")
    cb = fig.colorbar(im, cax=panel(fig, 3.00, 4.35, 3.11, 6.22))
    cb.set_label("Target union retained (%)", size=8, labelpad=2)

    names = {"Ankylosing_Spondylitis_B27": "AS (B*27:05/04)",
             "Allopurinol_Abacavir_B58": "SCAR (B58/B57)",
             "CTX_SCAR_B_Pocket": "Co-trimox. (B44/38)",
             "NVP_SCAR_C_Fpocket": "Nevirapine (C F-pkt)",
             "Psoriasis_Epidermal_ClassI": "Psoriasis (Cw6/B57)",
             "Myositis_Behcet_Birdshot_ERAP": "Myositis/8.1+ERAP",
             "T1D_Islet_ClassI": "T1D (A*24/B*39/18)",
             "CBZ_CrossLocus_SCAR": "CBZ (B*15:02/A*31)"}
    fam = table(CHM / "trans_ethnic_clinical_hla_families.tsv").set_index("family_id").loc[list(names)]
    y = np.arange(len(fam), dtype=float)
    y[5:] += .5
    d.axhspan(-.6, 3.5, color="#EDF7F3", lw=0)
    d.axhspan(3.5, 4.68, color="#F4F4F5", lw=0)
    d.axhspan(4.68, 8.14, color="#EDF4FA", lw=0)
    d.axhline(4.68, ls="--", lw=.7, color=SLATE)
    for j, row in zip(y, fam.itertuples()):
        first, last = row.pct_full_bridged_lvl1, row.pct_full_bridged_lvl3
        d.hlines(j, first, last, color=NAVY, lw=1.3)
        d.scatter(first, j, s=32, facecolors="white", edgecolors=TEAL, lw=1, zorder=3)
        d.scatter(last, j, s=11, color=BLUE, linewidths=0, zorder=4)
        if pd.notna(row.lvl3_all_named_count):
            named = 100 * row.lvl3_all_named_count / row.n_transethnic_keystone_axes
            d.scatter(named, j - .34, marker="D", s=13, color=ORANGE, linewidths=0, zorder=3)
        enrich = row.lvl1_pocket_sharing_enrichment
        d.annotate(f"{enrich:.{1 if enrich >= 1 else 2}f}×", (109, j),
                   xytext=(18, 0), textcoords="offset points", ha="right", va="center", size=SMALL)
    d.annotate("Pocket", (109, -1.03), xytext=(18, 0), textcoords="offset points",
               ha="right", va="center", size=SMALL, color=SLATE, weight="bold", annotation_clip=False)
    for level, label in [(.45, "I  Shared pocket"), (4.0, "Boundary"), (5.04, "II  Divergent loci")]:
        note(d, 6, level, label, color=SLATE, ha="left")
    d.set(yticks=y, yticklabels=list(names.values()), ylim=(8.14, -.6), xlim=(-6, 126),
          xticks=[0, 25, 50, 75, 100], xlabel="Eligible sources covering the set (%)")
    d.legend(handles=[key("L1 (1 pair)", TEAL, hollow=True), key("L3 reachable", BLUE),
                      key("L3 all named", ORANGE, "D")],
             loc="lower right", bbox_to_anchor=(1.0, 1.11), ncol=3, columnspacing=.65, handlelength=.85)
    save_figure(fig, "fig3_transethnic_hla_and_ancestry_cliffs")


def make_fig4():
    fig = new_figure(7.4, 6.2)
    tags(fig, [(.08, "AB"), (3.10, "CD")])
    a = panel(fig, .62, .40, 3.54, 2.51)
    b = panel(fig, 4.28, .61, 7.29, 2.51)
    c = panel(fig, 2.02, 3.78, 3.89, 5.63)
    d = panel(fig, 4.16, 3.78, 7.27, 5.63, sharey=c)
    rungs = ["rung1_all_pairs", "rung3_nonoverlapping_ge9", "rung4_distant_ge30_dH6"]
    eq = summary()["module_5_rank_equalized_independence_and_milp"]["rank_equalized_ladder_skin1000_alpha3"]
    raw = table(P3 / "exp3a_redundancy_ladder.tsv").pivot(index="rung_id", columns="predictor", values="cond_union_ratio").loc[rungs]
    ms = table(P3 / "exp3b_measured_monoallelic_ms.tsv").set_index("condition").loc[
        ["all_unique_protein_9mers", "nonoverlapping_ge9_dH6", "distant_ge30_dH6"]]
    curves = [([eq[k + "_ratio"] for k in rungs], TEAL, "-o", "Rank-equalized NetMHCpan"),
              (raw.netmhcpan, BLUE, "-s", "Raw NetMHCpan 4.2"),
              (raw.mhcflurry, ORANGE, "--^", "Raw MHCflurry 2.2"),
              (ms.cond_union_ratio, PLUM, ":D", f"Monoallelic MS ({ms.n_multi_ligand_proteins.iloc[0]:,} proteins)")]
    a.axhline(1, ls="--", color=GRAY, lw=.65)
    for values, color, style, name in curves:
        a.plot(range(3), list(values), style, ms=5 if style == "-s" else 4,
               mfc="none" if style == "-s" else color, lw=1.25, color=color, label=name)
    for value, offset, color in [(raw.netmhcpan.iloc[-1], 5, BLUE),
                                 (curves[0][0][-1], 0, TEAL),
                                 (ms.cond_union_ratio.iloc[-1], -3, PLUM)]:
        a.annotate(f"{value:.3f}", (2, value), xytext=(6, offset), textcoords="offset points",
                   color=color, va="center", size=SMALL)
    a.set(ylim=(.846, 1.014), xlim=(-.27, 2.56), xticks=range(3),
          xticklabels=["All sliding\nwindows", "Non-overlapping\n(≥9 aa)",
                       r"\sffamily Distant" + "\n" + r"\sffamily ($\ge$30 aa, $d_{\mathrm{H}} \ge 6$)"],
          ylabel="Observed / matched-null HLA union")
    # Set a publication-size script font for the distance subscript.
    a.get_xticklabels()[-1].set_usetex(True)
    a.get_xticklabels()[-1].set_size(7.2)
    a.get_xticklabels()[-1].set_linespacing(1.48)
    a.legend(loc="lower right", labelspacing=.22)

    ep = joint_carriage().loc[
        ["EUR", "AMR", "AFR", "EAS", "SAS"]]
    x = np.arange(len(ep))
    for column, offset, color, label in [
        ("pct_A0201", -.26, BLUE, "HLA-A*02:01+"),
        ("pct_A0201_and_ERAP2_pos", 0, TEAL, "A*02:01+ & ERAP2+"),
        ("pct_ERAP1_Hap10_carrier", .26, ORANGE, "ERAP1 Hap10")]:
        b.bar(x + offset, ep[column], width=.24, color=color, label=label)
        if column + "_upper" in ep:
            b.errorbar(x + offset, ep[column], yerr=[np.zeros(len(x)), ep[column + "_upper"] - ep[column]],
                       fmt="none", capsize=1.6, lw=.75, color=INK)
    joint = ep.pct_A0201_and_ERAP2_pos
    upper = ep.pct_A0201_and_ERAP2_pos_upper
    for j, (value, bound) in enumerate(zip(joint, upper)):
        note(b, j, bound + 1.55, f"{value:.1f}%", va="bottom", rotation=90, weight="bold", color=TEAL)
    ratio = joint["EUR"] / joint["SAS"]
    b.plot([x[0], x[0], x[-1], x[-1]], [59.5, 62, 62, 44.5], lw=.85, color=ROSE)
    note(b, x.mean(), 64, f"~{ratio:.0f}× collapse ({joint['EUR']:.1f}% → {joint['SAS']:.1f}%)",
         va="bottom", color=ROSE, weight="bold")
    b.set(xticks=x, xticklabels=ep.index, ylim=(0, 72), ylabel="1000 Genomes carrier rate (%)")
    b.legend(loc="lower center", bbox_to_anchor=(.50, 1.01), ncol=2, labelspacing=.18)

    systems = {"A375_Hap10_vs_Hap2": "A-375 Hap10/Hap2",
               "HAP1_ERAP1_KO_vs_WT": "HAP1 ERAP1-KO",
               "B51_ERAP1_KO_vs_WT": "721.221-B*51 ERAP1-KO",
               "B51_ERAP2_KO_vs_WT": "721.221-B*51 ERAP2-KO",
               "SILAC_W632_ERAP2_KO": "SILAC W6/32 ERAP2-KO",
               "SILAC_A29_ERAP2_KO": "SILAC A*29:02 ERAP2-KO",
               "B51_DOUBLE_KO_c1_vs_WT": "721.221-B*51 double KO",
               "B51_CloneControl_c1_vs_c19": "Clonal drift ctrl (c1/c19)"}
    data = table(ERAP / "test_b_strict_9mers.tsv").set_index("system").loc[list(systems)]
    y = np.arange(len(data))
    colors = [TEAL] * 3 + [BLUE] * 3 + [GRAY] * 2
    c.barh(y, data.icc_y_resid_nonov, height=.52, color=colors)
    c.axvline(0, color=INK, lw=.8)
    drift = data.at["B51_CloneControl_c1_vs_c19", "icc_y_resid_nonov"]
    c.axvline(drift, color=GRAY, ls="--", lw=.8)
    note(c, drift, -.98, f"Clonal drift ({drift:.3f})", color=SLATE, ha="right")
    c.set(yticks=y, yticklabels=[f"{systems[k]} ($n$={v})" for k, v in data.n_nonov_qb_proteins.items()],
          xlim=(-.085, .126), ylim=(len(y) - .46, -.57), xticks=[-.05, 0, .05, .10],
          xlabel="Residualized 9-mer ICC")
    c.legend(handles=[Patch(color=color, label=label) for color, label in
                      [(TEAL, "ERAP1"), (BLUE, "ERAP2"), (GRAY, "Double KO / control")]],
             loc="lower right", bbox_to_anchor=(1, 1.14), ncol=3, handlelength=1)
    d.tick_params(axis="y", left=False, labelleft=False)
    d.axvline(1, color=GRAY, ls="--", lw=.8)
    for j, row in enumerate(data.itertuples()):
        odds, p = row.fail_concordance_OR, row.p_fail_concordance_perm
        color = ORANGE if p < .05 else SLATE
        d.hlines(j, 1, odds, color=color, lw=1.45)
        d.scatter(odds, j, s=19, color=color, zorder=3)
        if p < .05:
            note(d, odds, j - .32, f"OR = {odds:.2f} ($p$ = {p:.3f})",
                 ha="right" if odds > 2 else "left", color=color, weight="bold")
    d.set_xscale("log", base=2)
    d.set(xlim=(.5, 6.2), xticks=[.5, 1, 2, 4], xticklabels=["0.5", "1", "2", "4"],
          xlabel="Sibling depletion odds ratio")
    d.legend(handles=[key("Perm. $p$ < 0.05", ORANGE), key("n.s.", SLATE)],
             loc="lower center", bbox_to_anchor=(.5, 1.14), ncol=2)
    save_figure(fig, "fig4_hla_erap_nonoverlapping_independence")


def make_fig5():
    fig = new_figure(7.4, 6.0)
    tags(fig, [(.08, "AB"), (3.02, "CD")])
    a = panel(fig, .60, .58, 3.54, 2.49)
    b = panel(fig, 4.30, .48, 7.26, 2.49)
    c = panel(fig, .60, 3.52, 3.54, 5.41)
    d = panel(fig, 4.90, 3.52, 7.29, 5.41)
    milp = table(CHM / "submodular_milp_rank_equalized.tsv")
    targets = [80, 90, 95, 100]
    counts = milp.loc[milp.union_donors_2693.ge(1347), [f"exact_k_{t}" for t in targets]]
    # Each target's denominator includes only solved optimizations.
    bins = counts.clip(upper=4)
    x, base = np.arange(len(targets)), np.zeros(len(targets))
    for k, color, label in [(1, BLUE, "1 pair"), (2, TEAL, "2 pairs"),
                            (3, ORANGE, "3 pairs"), (4, PLUM, "≥4 pairs")]:
        values = (100 * bins.eq(k).sum() / bins.count()).to_numpy()
        a.bar(x, values, bottom=base, width=.69, color=color, label=label)
        for j, v in enumerate(values):
            if v >= 10:
                note(a, j, base[j] + v / 2, f"{v:.1f}%", color="white", weight="bold")
        base += values
    a.legend(loc="lower center", bbox_to_anchor=(.5, 1.015), ncol=4, handlelength=1.0)
    a.set(xticks=x, xticklabels=[f"{t}%" for t in targets], ylim=(0, 101),
          xlabel=r"Target share of global diploid union ($c$)",
          ylabel=f"Broad protein pairs (%, $n$ = {len(counts)})")
    note(a, .022, 1.085, r"\sffamily $k^*(c)$", transform=a.transAxes,
         usetex=True, size=7.2, color=INK)

    scores = table(ERAP / "test_c_submodular_erap_comparison.tsv")
    curves = scores.pivot(index="budget_m", columns="strategy", values="joint_both_all").sort_index()
    bounds = table(ERAP / "fixed_panel_dependence.tsv").iloc[0]
    b.plot(curves.index, curves.hla_submodular, color=BLUE, lw=1.7, marker="o", ms=5,
           label="HLA-greedy")
    b.plot(curves.index, curves.top_hla_broad, color=GRAY, lw=.95, ls="--", marker="s", ms=3,
           mfc="white", label="Top-breadth")
    end = curves.index.max()
    at_bound = end + .28
    bracket(b, at_bound, bounds.dependence_lower_pct, bounds.dependence_upper_pct, .075, TEAL)
    b.scatter(at_bound, bounds.deduplicated_pct, color=TEAL, marker="D", s=22, zorder=3)
    b.annotate(f"{curves.hla_submodular.iloc[0]:.1f}%", (curves.index.min(), curves.hla_submodular.iloc[0]),
               xytext=(0, 9), textcoords="offset points", ha="center", color=BLUE, fontsize=SMALL)
    b.annotate(f"{curves.hla_submodular.iloc[-1]:.1f}%", (end, curves.hla_submodular.iloc[-1]),
               xytext=(-4, 6), textcoords="offset points", ha="right", color=BLUE, fontsize=SMALL)
    note(b, 4.10, bounds.dependence_upper_pct + 1.1,
         f"{bounds.dependence_lower_pct:.1f}%–{bounds.dependence_upper_pct:.1f}%", color=TEAL)
    b.annotate(f"{bounds.deduplicated_pct:.1f}%*", (at_bound, bounds.deduplicated_pct),
               xytext=(3.55, 16.5), ha="center", va="top", fontsize=SMALL, color=TEAL,
               arrowprops=dict(arrowstyle="-", color=TEAL, lw=.7, shrinkB=4))
    b.legend(loc="upper left")
    b.set(xlim=(.75, 4.75), ylim=(11, 28), xticks=curves.index,
          xticklabels=[f"$m$={m}" for m in curves.index], xlabel="Peptide-pair budget",
          ylabel="Projected HLA + ERAP coverage (%)")

    hap = table(ERAP / "hap1_rank_marginal_survival.tsv").iloc[0]
    heights = hap[["rank1_survival_pct", "rank2_survival_pct", "rank3_survival_pct",
                   "observed_pct", "independent_pct"]].to_numpy(dtype=float)
    x = np.array([0, 1, 2, 3.65, 4.85])
    c.bar(x, heights, width=.58, color=["#90ABC3"] * 3 + [BLUE, GRAY])
    c.axvline(2.80, ymax=.925, ls="--", lw=.65, color=GRAY)
    for center, value in zip(x, heights):
        note(c, center, value + 1.1, f"{value:.1f}%", va="bottom", weight="bold")
    c.plot([x[3], x[3], x[4], x[4]], [77, 79, 79, 77], color=INK, lw=.8)
    note(c, (x[3] + x[4]) / 2, 80.5, f"{signed(hap.delta_pp)} pp*", va="bottom", ha="center")
    note(c, 1, 56, "Single-peptide retention", color=SLATE)
    c.plot([0, 0, 2, 2], [49, 51, 51, 49], color=GRAY, lw=.7)
    c.set(xticks=x, xticklabels=["Rank 1", "Rank 2", "Rank 3", "Observed\n≥1", "Indep.\nmarginals"],
          xlim=(-.62, 5.55), ylim=(0, 88), ylabel=r"HAP1 $\mathit{ERAP1}$-KO protein survival (%)")
    note(c, .01, .97, f"$n$ = {int(hap.proteins):,} proteins", transform=c.transAxes,
         color=SLATE, ha="left", va="top")

    expr = table(CHM / "figure5c_gene_expression.tsv").sort_values("nCPM", ascending=False)
    y = np.arange(len(expr))
    d.set_xscale("log")
    d.grid(axis="x", color=GRAY, alpha=.25, lw=.55)
    d.hlines(y, .1, expr.nCPM, color="#8EBAD0", lw=1.7)
    d.scatter(expr.nCPM, y, s=23, color=BLUE)
    for j, value in enumerate(expr.nCPM):
        d.annotate(f"{value:,.1f} nCPM", (value, j), xytext=(0, 6),
                   textcoords="offset points", ha="center" if j == 0 else "left",
                   va="bottom", weight="bold", fontsize=SMALL)
    ticks = [.1, 1, 10, 100, 1000, 10000]
    d.set(yticks=y, yticklabels=expr["Cell type"].str.capitalize(), ylim=(len(y) - .55, -.6),
          xlim=(.1, 45000), xticks=ticks, xticklabels=[f"{v:g}" for v in ticks],
          xlabel=rf"$\mathit{{{expr['Gene name'].unique().item()}}}$ expression (nCPM, log scale)")
    d.xaxis.set_minor_locator(NullLocator())
    save_figure(fig, "fig5_global_diploid_relay_panels")


def make_fig6():
    fig = new_figure(7.5, 6.0)
    tags(fig, [(.39, "AB"), (3.13, "CD")])
    a = panel(fig, .61, .64, 3.57, 2.48)
    b = panel(fig, 4.91, .64, 7.40, 2.48)
    c = panel(fig, .61, 3.57, 3.57, 5.42)
    d = panel(fig, 4.33, 3.57, 7.36, 5.42)
    esc = driver_benchmark()
    tissue = table(P3 / "exp3c_pxd019643_disjoint_selection.tsv")
    iedb = table(P3 / "exp3c_iedb_viral_tcell_selection.tsv")
    for ax, data, measure, scale in [(a, esc, "mean_measured_donor_cov_all", 100),
                                     (c, tissue, "mean_donor_eluted_recovery_pct", 1),
                                     (d, iedb, "mean_confirmed_tcell_donor_cov_pct", 1)]:
        for strategy, label, color, ls, marker in STRATEGIES:
            rows = data.loc[data.strategy.eq(strategy)].sort_values("budget_m")
            ax.plot(rows.budget_m, rows[measure] * scale, label=label, ls=ls, marker=marker,
                    mfc="none" if strategy in ("allele_greedy", "top_score") else color,
                    color=color, lw=1.35, ms=5.0 if strategy == "allele_greedy" else 3.7)
        ax.set_xticks(sorted(data.budget_m.unique()))
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .995), ncol=4,
               columnspacing=1.8, handlelength=2)
    end = int(esc.budget_m.max())
    final = esc.loc[esc.budget_m.eq(end)].set_index("strategy")
    sub = final.loc["diploid_submodular"]
    low = final.at["top_score", "mean_measured_donor_cov_all"] * 100
    high = sub.mean_measured_donor_cov_all * 100
    bracket(a, end + .12, low, high, .06, SLATE)
    p = sub.submod_vs_top_paired_boot_p
    p_text = "$p$ < 10⁻³" if p < .001 else f"$p$ = {p:.3f}"
    note(a, end + .28, high + 3.0, f"{signed(sub.paired_gain_vs_top_score_donors_pp)} pp ({p_text})",
         color=BLUE, va="bottom", ha="right", weight="bold")
    a.set(xlim=(.85, 4.55), ylim=(42, 92),
          xlabel=f"Assayed peptides ({assay_hla_count()}-HLA cells, {esc.n_genes.unique().item()} genes)",
          ylabel="Assay-projected donor reach (%)")

    sensitivity = table(P3 / "driver_four_peptide_sensitivity.tsv")
    units = ["gene", "mutation", "gene_disjoint"]
    sizes = sensitivity.groupby("unit")["groups"].first()
    b.axvline(0, color=GRAY, lw=.9, ls="--")
    for edge in (.5, 1.5):
        b.axhline(edge, color=LIGHT, lw=.65)
    for j, unit in zip([2, 1, 0], units):
        rows = sensitivity.loc[sensitivity.unit.eq(unit)]
        for row in rows.itertuples():
            net = row.predictor == "netmhcpan"
            y = j if len(rows) == 1 else j + (.14 if net else -.14)
            color, mark = (BLUE, "o") if net else (ORANGE, "s")
            lo, hi = row.ci_low_pp, row.ci_high_pp
            if pd.notna(row.audit_ci_low_pp) and pd.notna(row.audit_ci_high_pp):
                lo, hi = row.audit_ci_low_pp, row.audit_ci_high_pp
            b.errorbar(row.gain_pp, y, xerr=[[row.gain_pp - lo], [hi - row.gain_pp]],
                       color=color, fmt=mark, ms=3.9, lw=1, capsize=2)
            note(b, hi + .27, y, f"{signed(row.gain_pp)} pp", ha="left", color=color, weight="bold")
    b.set(yticks=[2, 1, 0], yticklabels=[f"Pooled driver genes\n($n$ = {sizes['gene']})",
                                         f"Single mutation\n({sizes['mutation']} groups)",
                                         f"MHCflurry 8-mer\nfiltered ($n$ = {sizes['gene_disjoint']})"],
          xlim=(-2.2, 12.8), ylim=(-.68, 2.54), xlabel="Four-peptide gain over peak score (pp)")
    b.legend(handles=[key("NetMHCpan", BLUE), key("MHCflurry", ORANGE, "s")],
             loc="lower right", ncol=2, handlelength=.8, labelspacing=.2)

    c.set(xlim=(.84, 4.25), ylim=(0, 3.95),
          xlabel=f"Assayed peptides (autopsy MS; {tissue.n_genes.unique().item()} genes, {tissue.n_typed_donors.unique().item()} donors)",
          ylabel="Eluted donor recovery (%)")

    pool = iedb.loc[iedb.strategy.isin([s[0] for s in STRATEGIES])]
    start = pool.loc[pool.budget_m.eq(pool.budget_m.min())].set_index("strategy")
    d.annotate(f"A*02:01: {start.at['a02_priority', 'mean_confirmed_tcell_donor_cov_pct']:.1f}%",
               (1, start.at["a02_priority", "mean_confirmed_tcell_donor_cov_pct"]), (1.12, 24.5),
               color=ORANGE, fontsize=SMALL, arrowprops=dict(arrowstyle="-|>", lw=.7, color=ORANGE))
    d.set(xlim=(.85, 4.25), ylim=(10, 34),
          xlabel=f"Assayed peptides (IEDB pools)\n{iedb.n_viral_proteins.unique().item()} viral proteins",
          ylabel="Confirmed CD8+ donor reach (%)")
    save_figure(fig, "fig6_blinded_validation_regimes")


def main():
    for make_figure in (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_fig6):
        make_figure()


if __name__ == "__main__":
    main()
