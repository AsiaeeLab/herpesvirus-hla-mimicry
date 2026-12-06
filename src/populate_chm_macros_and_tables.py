#!/usr/bin/env python3
"""Generate paper/generated_macros.tex and paper/tables_generated.tex for Cell Host & Microbe rebuild."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd

from src.paths import get_config_dir, get_results_dir, repo_root

CHM = get_results_dir() / "chm_suite"
PAPER = repo_root() / "paper"
BACKUP_MACROS = Path(os.environ.get("BASE_MACROS_PATH", get_config_dir() / "phase3_macros.tex"))


def main() -> None:
    PAPER.mkdir(parents=True, exist_ok=True)
    master = json.loads((CHM / "manuscript_summary.json").read_text())
    m1a = master["module_1a_pdb_3d_contacts"]
    m1b_n = master["module_1b_rank_equalization_netmhcpan"]
    m1b_f = master["module_1b_rank_equalization_mhcflurry"]
    m2 = master["module_2_keystone_conservation_and_memory"]
    m4 = master["module_4_rank_equalized_equity_and_clinical_families"]
    m5 = master["module_5_rank_equalized_independence_and_milp"]

    eq_reg = m4["rank_equalized_population_equity"]["by_region"]
    fam_df = pd.read_csv(CHM / "trans_ethnic_clinical_hla_families.tsv", sep="\t")
    conv_df = pd.read_csv(CHM / "dense_motif_summary.tsv", sep="\t").set_index("min_convergent_herpesviruses")
    atlas = pd.read_csv(CHM / "peripheral_atlas_by_organ.tsv", sep="\t").set_index("organ")

    # Start from the archived Phase 1–3 values used by the supplement.
    base_lines = [
        ln for ln in BACKUP_MACROS.read_text().splitlines()
        if ln.strip() and not ln.strip().startswith("%")
    ]

    new_macros = [
        ("nPdbStructures", f"{m1a['n_9mer_tcr_pmhc_structures']}"),
        ("pdbTcrBulgeThreeEightPct", f"{m1a['p3_p8_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbTcrBulgeFourEightPct", f"{m1a['p4_p8_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbTcrAnchorTwoNinePct", f"{m1a['p2_p9_share_of_all_tcr_contacts'] * 100:.1f}"),
        ("pdbAnchorGrooveFracPct", f"{m1a['p2_p9_hla_vs_total_contact_fraction'] * 100:.1f}"),
        ("pdbMedBulgeThreeEightPct", f"{m1a['per_structure_median_p3_p8_tcr_share'] * 100:.1f}"),
        ("rawNetCtoBRatio", f"{m1b_n['raw_C_to_B_binder_inflation_ratio']:.2f}"),
        ("rawNetCtoARatio", f"{m1b_n['raw_C_to_A_binder_inflation_ratio']:.2f}"),
        ("rawFluCtoBRatio", f"{m1b_f['raw_C_to_B_binder_inflation_ratio']:.2f}"),
        ("rawFluCtoARatio", f"{m1b_f['raw_C_to_A_binder_inflation_ratio']:.2f}"),
        ("eqBindersPerAllele", f"{m1b_n['equalized_binders_per_allele']:,}"),
        ("eqNetJointPairs", f"{m1b_n['n_joint_pairs_equalized']:,}"),
        ("eqFluJointPairs", f"{m1b_f['n_joint_pairs_equalized']:,}"),
        ("eqNetSources", f"{m4['rank_equalized_population_equity']['n_source_pairs_equalized']:,}"),
        ("herpMeanCtcrPct", f"{m2['herpesvirus_mean_C_tcr'] * 100:.1f}"),
        ("herpUniversalPct", f"{m2['herpesvirus_mean_frac_universal_95pct'] * 100:.1f}"),
        ("rnaUniversalPct", f"{m2['rna_virus_mean_frac_universal_95pct'] * 100:.1f}"),
        ("herpIedbTotal", f"{m2['herpesvirus_iedb_cd8_total']:,}"),
        ("herpMimicIedbTotal", f"{m2['herpesvirus_mimicry_iedb_cd8_total']:,}"),
        ("pxdPeriphSixOrganTotal", f"{atlas.loc['All six', 'distinct_ligands']:,}"),
        ("pxdPeripheralELFiltered", f"{atlas.loc['All six', 'el_filtered']:,}"),
        ("convFiveDenseObs", f"{int(conv_df.loc[5, 'obs_human_dense_bulges']):,}"),
        ("convFiveDenseEnr", f"{conv_df.loc[5, 'ind_lineage_enrichment_dense']:.2f}"),
        ("convFiveDenseZ", f"{conv_df.loc[5, 'ind_lineage_z_dense']:+.1f}"),
        ("eqAZeroTwoEUR", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoAMR", f"{eq_reg['AMR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoEAS", f"{eq_reg['EAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoAFR", f"{eq_reg['AFR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoSAS", f"{eq_reg['SAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffSASPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['SAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffAFRPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['AFR']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqAZeroTwoCliffEASPP", f"{eq_reg['EUR']['a02_fixed_cov_lower_pct'] - eq_reg['EAS']['a02_fixed_cov_lower_pct']:.1f}"),
        ("eqRungOneRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung1_all_pairs_ratio']:.3f}"),
        ("eqRungThreeRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung3_nonoverlapping_ge9_ratio']:.3f}"),
        ("eqRungFourRatio", f"{m5['rank_equalized_ladder_skin1000_alpha3']['rung4_distant_ge30_dH6_ratio']:.3f}"),
        ("eqGreedyExactPct", f"{m5['rank_equalized_submodular_milp']['greedy_exact_match_pct']:.1f}"),
        ("eqBroadMeanK", f"{m5['rank_equalized_submodular_milp']['broad_mean_exact_k_100']:.2f}"),
        ("eqMaxExactK", f"{m5['rank_equalized_submodular_milp']['max_exact_k_100']}"),
    ]

    for organ, row in atlas.drop(index="All six").iterrows():
        new_macros.append(("pxdPeripheralMatch" + organ, f"{int(row.matched_ligands):,}"))

    from src.remediation_macros import values
    updates = values()
    # Replace existing definitions in place and append genuinely new commands.
    for i, line in enumerate(base_lines):
        match = re.match(r"\\newcommand\{\\([A-Za-z]+)\}", line)
        if match and match[1] in updates:
            name = match[1]
            base_lines[i] = match[0] + "{" + updates.pop(name) + "}"
    new_macros.extend(updates.items())
    header = ["% Auto-generated by src/populate_chm_macros_and_tables.py — DO NOT EDIT MANUALLY"]
    for name, val in new_macros:
        base_lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    (PAPER / "generated_macros.tex").write_text("\n".join(header + base_lines) + "\n")

    # Build Table 1: Eight Published Clinical HLA Class I Risk-Allele Families & Haplotype Benchmarks
    cite_map = {
        "NVP_SCAR_C_Fpocket": "\\citep{pavlos2017nevirapine}",
        "CTX_SCAR_B_Pocket": "\\citep{li2025cotrimoxazole}",
        "Allopurinol_Abacavir_B58": "\\citep{mallal2008abacavir,campbell2025allopurinol}",
        "Ankylosing_Spondylitis_B27": "\\citep{evans2011erap1,yang2022}",
        "Psoriasis_Epidermal_ClassI": "\\citep{feng2009psoriasis,okada2014psoriasis}",
        "CBZ_CrossLocus_SCAR": "\\citep{chung2004cbz,mccormack2011cbz}",
        "T1D_Islet_ClassI": "\\citep{nejentsev2007t1d}",
        "Myositis_Behcet_Birdshot_ERAP": "\\citep{kirino2013behcet,rothwell2016myositis,venema2021}",
    }
    label_map = {
        "Ankylosing_Spondylitis_B27": "Ankylosing spondylitis (B27 subtypes)",
        "Allopurinol_Abacavir_B58": "B58-supertype SCAR (allopurinol / abacavir)",
        "CTX_SCAR_B_Pocket": "Co-trimoxazole SCAR \\& B44/B38 SPBS cluster",
        "NVP_SCAR_C_Fpocket": "Nevirapine cutaneous HSR (C F-pocket)",
        "Psoriasis_Epidermal_ClassI": "Psoriasis epidermal class~I (Cw6/Cw12/B57)",
        "CBZ_CrossLocus_SCAR": "Carbamazepine cross-continental SCAR",
        "Myositis_Behcet_Birdshot_ERAP": "Myositis 8.1 \\& ERAP-epistatic class~I set",
        "T1D_Islet_ClassI": "Type 1 diabetes islet class~I modifiers",
    }
    order_ids = [
        "Ankylosing_Spondylitis_B27",
        "Allopurinol_Abacavir_B58",
        "CTX_SCAR_B_Pocket",
        "NVP_SCAR_C_Fpocket",
        "Psoriasis_Epidermal_ClassI",
        "CBZ_CrossLocus_SCAR",
        "Myositis_Behcet_Birdshot_ERAP",
        "T1D_Islet_ClassI",
    ]
    f_idx = fam_df.set_index("family_id")

    tab_lines = [
        "% Auto-generated by src/populate_chm_macros_and_tables.py — DO NOT EDIT MANUALLY",
        "\\begin{table}[!htbp]",
        r"\caption{\textbf{Clinical HLA set coverage across eligible source pairs.} "
        r"Each row includes all source pairs reaching at least two listed alleles under the archived NetMHCpan 2\% equalization. "
        r"Levels 1 and 2 give percentages covering all reachable alleles with one exact pair or one central motif. "
        r"Level 3 uses up to three non-overlapping pairs. Its two columns count sources covering every allele reachable by that source and every listed allele, respectively. Both use the same eligible-source denominator. "
        r"NA indicates an unavailable full-set count. Carriers count donors with a certain allele after correcting the HLA parser. "
        r"Donor retention is the archived level-3 mean fraction of source-reachable risk carriers retained, using the original donor calls. "
        r"Pocket enrichment compares family and locus-matched background Jaccard similarities. C*18:02 proxies C*18:01.}\label{tab:clinical_families}",
        r"\centering\scriptsize\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{p{35mm}p{32mm}rrrrrrr}",
        r"\toprule",
        r" & & & & \multicolumn{2}{c}{Reachable (\%)} & \multicolumn{2}{c}{Level 3 (sources)} & Archived \\",
        r"Clinical set & Evaluated alleles & Carriers & Pocket & L1 & L2 & All reachable & All named & Donor ret. \\",
        r"\midrule",
    ]
    for fid in order_ids:
        r = f_idx.loc[fid]
        total = int(r["n_transethnic_keystone_axes"])
        named = "NA" if pd.isna(r["lvl3_all_named_count"]) else f"{int(r['lvl3_all_named_count']):,}/{total:,}"
        alleles_short = str(r["risk_alleles"]).replace("HLA-", "")
        tab_lines.append(
            f"{label_map[fid]} {cite_map[fid]} & {alleles_short} & "
            f"{int(r['n_corrected_certain_carriers']):,} & "
            f"{r['lvl1_pocket_sharing_enrichment']:.2f}$\\times$ & "
            f"{r['pct_full_bridged_lvl1']:.1f}\\% & "
            f"{r['pct_full_bridged_lvl2']:.1f}\\% & "
            f"{int(r['lvl3_all_reachable_count']):,}/{total:,} & {named} & "
            f"{r['lvl3_risk_donor_retention_pct']:.1f}\\% \\\\"
        )
    tab_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (PAPER / "tables_generated.tex").write_text("\n".join(tab_lines) + "\n")
    from src.remediation_supplement import amend_supplement
    supp = PAPER / "supp_tables_generated.tex"
    if supp.is_file():
        supp.write_text(amend_supplement(supp.read_text()))
    print("Generated paper/generated_macros.tex and paper/tables_generated.tex successfully!")


if __name__ == "__main__":
    main()
