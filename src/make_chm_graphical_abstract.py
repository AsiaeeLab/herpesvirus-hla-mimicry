#!/usr/bin/env python3
"""Draw both graphical abstracts from the same verified measurements."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import repo_root
from src.make_chm_main_figures import (
    BLUE, CHM, INK, LIGHT, ORANGE, P3, PLUM, SLATE, TEAL, assay_hla_count,
    bracket, driver_benchmark, joint_carriage, organ_atlas, panel, publication_style,
    save_figure, signed, table,
)

ART = Path(os.environ.get("ARTWORK_DIR", repo_root() / "artwork"))
RAW = Path(os.environ.get("ARTWORK_RAW_DIR", ART / "raw"))
MINI = 6.8


def sprite(ax, filename, left_fraction=1.0):
    with Image.open(RAW / filename) as image:
        crop = image.crop((0, 0, int(image.width * left_fraction), image.height)).convert("RGB")
        rgb = np.asarray(crop)
    y, x = np.nonzero(rgb.min(axis=2) < 225)
    ax.imshow(rgb[y.min():y.max() + 1, x.min():x.max() + 1], interpolation="lanczos")
    ax.set_axis_off()


def page_text(fig, x, y, value, **style):
    width, height = fig.get_size_inches()
    return fig.text(x / width, 1 - y / height, value, va="top", **style)


def conservation_chart(fig, box, data):
    left, top, right, bottom = box
    image_bottom = top
    artwork = "raw_01_keystone_vs_rnavirus.png"
    if (RAW / artwork).is_file():
        image_bottom = top + .43 * (bottom - top)
        sprite(panel(fig, left, top, right, image_bottom), artwork, left_fraction=.46)
    ax = panel(fig, left + .03, image_bottom + .02, right - .03, bottom)
    for y, group, color in [(1, "Keystone_Herpesvirus", TEAL),
                            (0, "Acute_or_Rapidly_Evolving_RNA", ORANGE)]:
        values = 100 * data.loc[data.viral_class.eq(group), "mean_per_res_p47"].sort_values()
        label = (f"{len(values)} herpesviruses: {values.min():.1f}%–{values.max():.1f}%" if y else
                 f"RNA viruses: down to {values.min():.1f}%")
        ax.text(0, y + .38, label, transform=ax.get_yaxis_transform(), color=color,
                va="bottom", fontsize=MINI)
        ax.hlines(y, 84, 100.5, color=LIGHT, lw=.65)
        # Spread nearby observations vertically without moving their identity values.
        levels = []
        for value in values:
            nearby = {level for previous, level in levels if value - previous < .61}
            level = next(i for i in (0, 1, -1, 2, -2, 3, -3) if i not in nearby)
            levels.append((value, level))
        ax.scatter(values, [y + level * .13 for _, level in levels],
                   s=9, linewidths=0, color=color, zorder=3)
    ax.set(xlim=(83.5, 101.0), ylim=(-.24, 1.87))
    ax.set_axis_off()


def atlas_chart(fig, box, organs):
    left, top, right, bottom = box
    ax = panel(fig, left + .47, top + .19, right - .015, bottom - .02)
    y = np.arange(len(organs))
    ax.barh(y, organs.distinct_ligands, height=.48, color=LIGHT, label="Eluted")
    ax.barh(y, organs.matched_ligands, height=.48, color=BLUE, label="Matched")
    for j, share in enumerate(organs.share):
        ax.text(1, j, f"{share:.1f}%", ha="right", va="center", size=MINI,
                color=BLUE, transform=ax.get_yaxis_transform())
    ax.set(yticks=y, yticklabels=organs.index, xticks=[], ylim=(len(y) - .5, -.5),
           xlim=(0, organs.distinct_ligands.max() * 1.6))
    ax.tick_params(length=0, pad=2, labelsize=MINI)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.005), ncol=2, handlelength=.85,
              columnspacing=.65, fontsize=MINI, borderpad=0)


def reach_chart(fig, box, driver):
    left, top, right, bottom = box
    ax = panel(fig, left + .28, top + .31, right - .055, bottom - .25)
    pivot = driver.pivot(index="budget_m", columns="strategy", values="mean_measured_donor_cov_all") * 100
    for col, name, color, ls, marker in [
        ("diploid_submodular", "Diploid submodular", PLUM, "-", "o"),
        ("top_score", "Peak-score", "#94A3B8", "--", "s"),
    ]:
        ax.plot(pivot.index, pivot[col], ls=ls, marker=marker, ms=3, lw=1.2, color=color,
                label=f"{name} · {pivot[col].iloc[-1]:.1f}%")
    end = pivot.index.max()
    low, high = pivot.loc[end, ["top_score", "diploid_submodular"]]
    bracket(ax, end + .24, low, high, .09, PLUM)
    ax.annotate(f"{signed(high - low)} pp", (end + .24, high), xytext=(0, 4),
                textcoords="offset points", ha="right", color=PLUM, weight="bold", size=MINI)
    ax.set(xlim=(.78, end + .44), ylim=(40, 97), xticks=pivot.index, yticks=[50, 70],
           yticklabels=["50%", "70%"])
    ax.set_xlabel("Assayed peptides ($m$)", fontsize=7.8, labelpad=1.8)
    ax.tick_params(length=1.6, pad=1.5, labelsize=MINI)
    ax.legend(loc="lower left", bbox_to_anchor=(-.21, 1.01), fontsize=MINI,
              labelspacing=.12, borderpad=0, handlelength=1.25)


def build(wide):
    publication_style()
    organs, distinct = organ_atlas()
    cons = table(CHM / "conservation_units.tsv").iloc[0]
    matched = table(CHM / "viral_conservation_matched_form.tsv")
    driver = driver_benchmark()
    effect = table(P3 / "driver_four_peptide_sensitivity.tsv")
    gains = effect.loc[effect.predictor.eq("netmhcpan")].set_index("unit").gain_pp
    joint = joint_carriage().pct_A0201_and_ERAP2_pos
    panel_size = assay_hla_count()
    size = (7.2, 3.15) if wide else (6.2, 6.2)
    fig = plt.figure(figsize=size)
    title = ("Conserved herpesvirus motifs converge on peripheral\nself-peptides across HLA diversity"
             if wide else "Conserved herpesvirus motifs converge on\nperipheral self-peptides across HLA diversity")
    page_text(fig, .14, .06 if wide else .10, title, size=12.2 if wide else 12.5,
              weight="bold", color=INK, linespacing=1.22)
    page_text(fig, .14, .49 if wide else .55,
              f"Six-organ immunopeptidomics, population HLA/ERAP genetics, and {panel_size}-HLA panel benchmarks",
              size=7.4, color=SLATE)
    columns = 4 if wide else 2
    gutter = .16 if wide else .32
    card_w = (size[0] - .28 - (columns - 1) * gutter) / columns
    cards = [("Viral conservation", TEAL, f"{cons.central_mean_pct:.1f}% central identity",
              f"P4–P8 TCR core preserved\nacross {int(cons.herpes_species)} herpesviruses"),
             ("Six-organ self-ligands", BLUE, f"{distinct:,} peripheral nine-mers",
              f"{organs.share.min():.1f}%–{organs.share.max():.1f}% per organ\nmatch viral P4–P7 cores"),
             ("Two HLA bridging regimes", "#92501B", "Two population regimes",
              f"EUR → SAS A*02:01 + ERAP2\ncarriage falls ~{joint['EUR'] / joint['SAS']:.0f}-fold"),
             ("Four-peptide panels", PLUM, "Four-peptide panels",
              f"{signed(gains['gene'])} pp in {panel_size}-HLA gene pools\n({signed(gains['mutation'])} pp/mutation)")]
    for i, (name, color, lead, detail) in enumerate(cards):
        row, col = divmod(i, columns)
        top = .74 if wide else [.86, 3.56][row]
        left = .14 + col * (card_w + gutter)
        right = left + card_w
        fig.add_artist(Line2D([left / size[0], right / size[0]], [1 - top / size[1]] * 2,
                              lw=1.6, color=color, transform=fig.transFigure))
        if wide and i == 2:
            name = "Two HLA bridging\nregimes"
        page_text(fig, left, top + .07, name, size=8.6 if wide else 10,
                  weight="bold", color=color, linespacing=1.22)
        visual_top = top + (.43 if wide else .36)
        visual_bottom = top + (1.63 if wide else 1.78)
        box = left, visual_top, right, visual_bottom
        if i == 0:
            conservation_chart(fig, box, matched)
        elif i == 1:
            atlas_chart(fig, box, organs)
        elif i == 2:
            artwork = "raw_03_tcr_pmhc_groove_switch.png"
            text_top = visual_top if (RAW / artwork).is_file() else (visual_top + visual_bottom) / 2 - .15
            page_text(fig, (left + right) / 2, text_top, "Shared pocket: 1 pair\nDivergent loci: 3-pair relay",
                      size=MINI if wide else 7.4, color=color, ha="center", linespacing=1.22)
            if (RAW / artwork).is_file():
                sprite(panel(fig, left, visual_top + .30, right, visual_bottom), artwork)
        else:
            reach_chart(fig, box, driver)
        lead_top = visual_bottom + (.13 if wide else .14)
        page_text(fig, left, lead_top, lead, size=6.95 if wide else 9.3, weight="bold", color=INK)
        page_text(fig, left, lead_top + (.22 if wide else .26), detail, size=MINI if wide else 8,
                  color=SLATE, linespacing=1.25)
        if wide and col < columns - 1:
            x = (right + gutter / 2) / size[0]
            y = 1 - (visual_top + visual_bottom) / (2 * size[1])
            fig.add_artist(Line2D([x - .003, x + .002, x - .003], [y + .014, y, y - .014],
                                  color="#97AAB1", lw=.85, transform=fig.transFigure))
    stem = "graphical_abstract_wide" if wide else "graphical_abstract"
    save_figure(fig, stem)


def main():
    build(wide=True)
    build(wide=False)


if __name__ == "__main__":
    main()
